"""paperrag.concurrency.heavy_task_slot 단위 테스트.

실제 Redis에 의존하지 않도록 `_redis_client`를 손으로 만든 페이크로 교체한다
(코드 규칙 — 외부 서비스는 페이크로 대체해 오프라인 실행 가능하게).
페이크는 lease 방식이 쓰는 ZSET 연산(`time`/`eval`/`zadd`/`zrem`)만 흉내 낸다.
"""

import pytest

from paperrag.concurrency import _HOLDERS_KEY, HeavyTaskBusyError, heavy_task_slot
from paperrag.config import Settings


class _FakeRedis:
    """lease 세마포어가 쓰는 최소 Redis 연산만 흉내 내는 인메모리 페이크.

    ZSET(member=holder_id, score=만료 시각)을 dict로 모델링하고, acquire Lua
    스크립트의 효과(만료 holder 청소 → 여유 있으면 등록)를 `eval`에서 직접
    재현한다. `time`은 고정 서버 시각을 돌려주되 테스트가 조정할 수 있게 한다.
    """

    def __init__(self, now: float = 1000.0) -> None:
        self.zsets: dict[str, dict[str, float]] = {}
        self.now = now

    def ping(self) -> bool:
        return True

    def time(self) -> tuple[int, int]:
        seconds = int(self.now)
        microseconds = int(round((self.now - seconds) * 1_000_000))
        return seconds, microseconds

    def eval(self, script: str, numkeys: int, *args: object) -> int:
        key = str(args[0])
        now = float(args[1])  # type: ignore[arg-type]
        max_concurrency = int(args[2])  # type: ignore[arg-type]
        holder_id = str(args[3])
        expiry = float(args[4])  # type: ignore[arg-type]
        holders = self.zsets.setdefault(key, {})
        # ZREMRANGEBYSCORE key -inf now → 만료된(score <= now) holder 청소.
        for member in [m for m, score in holders.items() if score <= now]:
            del holders[member]
        if len(holders) < max_concurrency:
            holders[holder_id] = expiry
            return 1
        return 0

    def zadd(self, key: str, mapping: dict[str, float]) -> None:
        self.zsets.setdefault(key, {}).update(mapping)

    def zrem(self, key: str, member: str) -> None:
        self.zsets.get(key, {}).pop(member, None)


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def _holders(fake: _FakeRedis) -> dict[str, float]:
    return fake.zsets.get(_HOLDERS_KEY, {})


def test_disabled_when_max_concurrency_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """heavy_task_max_concurrency<=0이면 Redis 클라이언트를 아예 만들지 않고 통과시킨다."""

    def _raise_if_called(settings: Settings, **_kwargs: object) -> None:
        raise AssertionError("동시성 제한이 꺼져 있는데 Redis 클라이언트를 만들었다.")

    monkeypatch.setattr("paperrag.concurrency._redis_client", _raise_if_called)

    with heavy_task_slot(_settings(heavy_task_max_concurrency=0)):
        pass  # 예외 없이 통과해야 한다


def test_disabled_when_redis_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """redis 패키지가 없거나 연결에 실패하면(_redis_client가 None) 제한 없이 통과시킨다."""
    monkeypatch.setattr("paperrag.concurrency._redis_client", lambda settings, **_kw: None)

    with heavy_task_slot(_settings(heavy_task_max_concurrency=1)):
        pass  # 예외 없이 통과해야 한다


def test_acquires_and_releases_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """슬롯을 점유하면 holders에 1건 등록되고, 블록이 끝나면 반납돼 비어야 한다."""
    fake = _FakeRedis()
    monkeypatch.setattr("paperrag.concurrency._redis_client", lambda settings, **_kw: fake)
    settings = _settings(heavy_task_max_concurrency=1)

    with heavy_task_slot(settings):
        # 점유 중에는 holders ZSET에 정확히 1건(만료 시각은 미래).
        assert len(_holders(fake)) == 1
        assert next(iter(_holders(fake).values())) > fake.now

    # 반납 후에는 비어 있어야 한다.
    assert _holders(fake) == {}

    # 두 번째 점유도 문제없이 통과해야 한다(정확히 반납됐다는 증거).
    with heavy_task_slot(settings):
        assert len(_holders(fake)) == 1


def test_raises_busy_error_when_full(monkeypatch: pytest.MonkeyPatch) -> None:
    """동시 실행 개수 상한을 넘겨 슬롯이 없으면 HeavyTaskBusyError를 던져야 한다."""
    fake = _FakeRedis()
    monkeypatch.setattr("paperrag.concurrency._redis_client", lambda settings, **_kw: fake)
    # 대기 시간을 짧게 둬 busy 경로가 60초를 기다리지 않게 한다.
    settings = _settings(heavy_task_max_concurrency=1, heavy_task_semaphore_wait_seconds=0.05)

    with heavy_task_slot(settings):
        # 이미 한도(1)만큼 점유 중이므로 중첩 점유는 대기 후 실패해야 한다.
        with pytest.raises(HeavyTaskBusyError):
            with heavy_task_slot(settings):
                pass


def test_releases_slot_even_if_block_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """블록 안에서 예외가 나도 슬롯은 반납되어야 한다(다음 요청이 영구히 막히지 않도록)."""
    fake = _FakeRedis()
    monkeypatch.setattr("paperrag.concurrency._redis_client", lambda settings, **_kw: fake)
    settings = _settings(heavy_task_max_concurrency=1)

    with pytest.raises(ValueError):
        with heavy_task_slot(settings):
            raise ValueError("작업 중 실패")

    assert _holders(fake) == {}


def test_crashed_holder_is_reclaimed_via_lease_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    """점유 프로세스가 크래시해 반납하지 못한 슬롯(만료된 holder)은 다음 acquire가 회수해야 한다.

    과거 토큰 버킷 방식에서는 이 경우 토큰이 영구히 사라져 세마포어가 영구 고착됐다
    (배포 때마다 재현). lease 방식에서는 만료된 holder가 acquire 시 청소돼 자동 회수된다.
    """
    fake = _FakeRedis(now=1000.0)
    # 크래시해 반납 못 한 holder를 직접 심는다: 만료 시각(950)이 현재(1000)보다 과거 = 만료 상태.
    fake.zsets[_HOLDERS_KEY] = {"crashed-holder": 950.0}
    monkeypatch.setattr("paperrag.concurrency._redis_client", lambda settings, **_kw: fake)
    settings = _settings(heavy_task_max_concurrency=1, heavy_task_semaphore_wait_seconds=0.05)

    # 한도가 1인데 이미 crashed-holder가 있지만, 만료됐으므로 새 점유가 성공해야 한다.
    with heavy_task_slot(settings):
        holders = _holders(fake)
        assert "crashed-holder" not in holders  # 만료 holder는 청소됨
        assert len(holders) == 1  # 새 holder만 남음

    assert _holders(fake) == {}

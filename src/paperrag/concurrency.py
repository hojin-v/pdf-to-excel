"""Redis 기반 분산 세마포어 — 여러 프로세스에 걸쳐 "무거운 작업" 동시 실행 개수를 제한한다.

2026-07-12 실측(docs/guide/10-production-readiness.md, docs/reports/assessments/
2026-07-12-two-paper-ocr-evaluation.md)에서 Paddle OCR + BGE-M3 + Qwen2.5 7B를
동시에 상주시키면 7.5GiB급 환경에서 swap이 가득 차 요청이 실패하는 것이 확인됐다.
`threading.Semaphore` 하나로는 API 프로세스 내부의 스레드끼리만 조율할 수 있고
Celery worker(별도 프로세스, 여러 개일 수 있음)와는 자원을 공유하지 못하므로,
이미 인프라에 있는 Redis를 빌려 프로세스 경계를 넘는 카운팅 세마포어를 구현한다.

## 점유(lease) + 하트비트 방식 (2026-07-24 재구현)

과거에는 Redis 리스트를 토큰 버킷으로 써서 `BLPOP`으로 토큰을 빌리고 `finally`에서
`RPUSH`로 반납했다. 이 방식은 **토큰을 빌린 프로세스가 반납 전에 죽으면(컨테이너
재시작·SIGKILL) 토큰이 영구히 사라져 세마포어가 영구 고착**되는 치명적 한계가 있었다
(배포 때마다 재현돼 모든 OCR/LLM이 60초 대기 후 실패). 그래서 "점유에 만료 시간을
두고, 살아있는 동안 갱신하는" lease 방식으로 바꿨다.

- 점유 = `holders` ZSET에 (member=고유 holder_id, score=만료 시각)을 원자적으로 추가.
  단, 추가 전에 만료된 holder를 먼저 제거하고, 남은 개수가 `max_concurrency` 미만일
  때만 추가한다(전 과정 Lua 스크립트로 원자 실행).
- 점유 중에는 백그라운드 하트비트 스레드가 `lease/3`마다 score(만료 시각)를 갱신한다.
- 점유 프로세스가 죽으면 하트비트가 멈춰 lease가 만료되고, 다음 acquire가 그 만료
  holder를 청소하며 슬롯을 자동 회수한다 → **크래시해도 세마포어가 영구 고착되지 않는다.**
- 시간 기준은 Redis 서버 시간(`TIME`)을 써서 클라이언트 간 시계 어긋남을 피한다.

의도적으로 가용성을 우선한다 — redis 패키지가 없거나 Redis에 연결할 수 없으면
제한 없이 통과시킨다(이 세마포어는 최적화이지, 없으면 서비스가 멈춰야 하는 필수
안전장치가 아니다). `heavy_task_max_concurrency <= 0`이면 제한 자체를 끈다.
"""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread
from typing import Any

from paperrag.config import Settings, get_settings

logger = logging.getLogger(__name__)

# 점유 중인 holder들을 담는 ZSET: member = holder_id, score = 만료 시각(Redis 서버 초).
_HOLDERS_KEY = "paperrag:heavy_task_holders"

# acquire 원자 연산(Lua): (1) 만료된 holder 청소 → (2) 남은 점유 수 < max면 새 holder 등록.
# KEYS[1]=holders zset, ARGV[1]=now(초), ARGV[2]=max, ARGV[3]=holder_id, ARGV[4]=만료시각(초).
# 반환: 1=점유 성공, 0=한도 초과(대기 필요).
_ACQUIRE_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[2]) then
  redis.call('ZADD', KEYS[1], ARGV[4], ARGV[3])
  return 1
end
return 0
"""


class HeavyTaskBusyError(RuntimeError):
    """대기 시간 안에 슬롯을 얻지 못했을 때(=무거운 작업 슬롯이 이미 전부 점유 중)."""


def _redis_client(settings: Settings, *, socket_timeout: float = 5) -> Any | None:
    """redis 패키지가 없거나 연결에 실패하면 None을 반환한다(가용성 우선 원칙)."""
    try:
        import redis
    except ImportError:
        return None
    try:
        client = redis.Redis.from_url(
            settings.redis_url, socket_connect_timeout=2, socket_timeout=socket_timeout
        )
        client.ping()
    except Exception:
        return None
    return client


def _server_now(client: Any) -> float:
    """Redis 서버 시각(초, 소수점 포함)을 권위 시간원으로 사용한다.

    클라이언트(여러 컨테이너)의 로컬 시계가 서로 어긋나도 만료 판정이 일관되게
    하기 위함이다. `TIME`은 [초, 마이크로초] 배열을 반환한다.
    """
    seconds, microseconds = client.time()
    return float(seconds) + float(microseconds) / 1_000_000


def _acquire(client: Any, settings: Settings, holder_id: str, wait: float, lease: float) -> bool:
    """만료 holder를 청소하며 슬롯을 원자적으로 점유 시도한다. wait초 안에 못 얻으면 False.

    긴 `BLPOP` 하나로 대기하는 대신 짧은 폴링으로 재시도한다 — 그래야 만료 holder
    청소(크래시 회수)가 매 시도마다 일어나고, 소켓 타임아웃과 대기 시간이 어긋나
    예외가 새는 과거 문제도 사라진다.
    """
    deadline = time.monotonic() + wait
    while True:
        now = _server_now(client)
        acquired = client.eval(
            _ACQUIRE_LUA,
            1,
            _HOLDERS_KEY,
            now,
            settings.heavy_task_max_concurrency,
            holder_id,
            now + lease,
        )
        if int(acquired) == 1:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(1.0, remaining))


def _heartbeat(client: Any, holder_id: str, lease: float, stop: Event) -> None:
    """점유 중인 동안 lease(만료 시각)를 주기적으로 갱신한다. stop이 세워지면 종료.

    갱신이 멈추면(=프로세스 크래시) lease가 만료돼 다음 acquire가 슬롯을 회수한다.
    개별 갱신 실패는 무시하고 다음 주기에 재시도한다(일시적 Redis 오류가 즉시 슬롯을
    잃게 만들지 않도록). 계속 실패하면 결국 lease 만료로 자연히 회수된다.
    """
    interval = max(1.0, lease / 3)
    while not stop.wait(interval):
        try:
            client.zadd(_HOLDERS_KEY, {holder_id: _server_now(client) + lease})
        except Exception:
            logger.debug("무거운 작업 슬롯 하트비트 갱신 실패(다음 주기 재시도).")


@contextmanager
def heavy_task_slot(
    settings: Settings | None = None,
    *,
    timeout_seconds: float | None = None,
) -> Iterator[None]:
    """Paddle OCR 프로세스 실행·LLM 호출 등 "무거운 작업" 블록을 감싸 동시 실행 개수를 제한한다.

    `heavy_task_max_concurrency`가 0 이하이면 제한 없이 통과시킨다(단일 사용자
    환경·테스트 등). 그 외에는 lease를 점유해 블록을 실행하고, 점유 중에는 하트비트로
    lease를 갱신하며, 끝나면 lease를 반납한다. 대기 시간 안에 슬롯을 못 얻으면
    `HeavyTaskBusyError`를 던져 호출자가 "지금은 처리 중이니 나중에 다시"라는 명시적
    응답(HTTP 503 등)을 만들 수 있게 한다. 크래시로 점유 프로세스가 죽어도 lease가
    만료돼 슬롯이 자동 회수되므로 세마포어가 영구 고착되지 않는다.
    """
    active_settings = settings or get_settings()
    if active_settings.heavy_task_max_concurrency <= 0:
        yield
        return

    wait = (
        active_settings.heavy_task_semaphore_wait_seconds
        if timeout_seconds is None
        else timeout_seconds
    )
    lease = active_settings.heavy_task_lease_seconds
    # 폴링 간격이 짧아 소켓 타임아웃이 대기 시간과 얽히지 않지만, 여유 있게 잡는다.
    client = _redis_client(active_settings, socket_timeout=10)
    if client is None:
        # Redis를 못 쓰면 제한 자체를 포기하고 통과시킨다 — 이 세마포어가 없어서
        # OCR/LLM 파이프라인 전체가 막히는 것은 이 최적화의 목적과 어긋난다.
        logger.warning("Redis에 연결할 수 없어 무거운 작업 동시성 제한을 건너뜁니다.")
        yield
        return

    holder_id = uuid.uuid4().hex
    if not _acquire(client, active_settings, holder_id, wait, lease):
        logger.warning(
            "무거운 작업 슬롯 %d개가 모두 사용 중이라 %.0f초 대기 후 포기했습니다.",
            active_settings.heavy_task_max_concurrency,
            wait,
        )
        raise HeavyTaskBusyError(
            f"{active_settings.heavy_task_max_concurrency}개의 동시 작업 슬롯이 모두 "
            "사용 중입니다. 잠시 후 다시 시도하세요."
        )

    stop = Event()
    heartbeat = Thread(
        target=_heartbeat,
        args=(client, holder_id, lease, stop),
        name="heavy-task-heartbeat",
        daemon=True,
    )
    heartbeat.start()
    try:
        yield
    finally:
        stop.set()
        heartbeat.join(timeout=2)
        try:
            client.zrem(_HOLDERS_KEY, holder_id)
        except Exception:
            # 반납(ZREM) 실패는 조용히 넘어간다 — lease가 만료되면 다음 acquire가
            # 어차피 이 holder를 청소하므로 슬롯이 영구히 새지 않는다.
            logger.debug("무거운 작업 슬롯 반납(ZREM) 실패 — lease 만료로 자동 회수됨.")

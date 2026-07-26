"""STEP 6 keywords — 키워드 표기 정규화와 논문-키워드 점수 산식.

`normalize()`는 키워드 표기를 정규화(연속 공백 축약 + 소문자화)해 "정확 매칭률"을
확보하는 DESIGN.md §2의 근거를 구현한 것이다. 여기서 만든 정규화 키워드는
`repository.upsert_keyword`가 `keywords.keyword`(UNIQUE) 값으로 사용하며, 동일 정규화
키워드가 없을 때는 임베딩 유사도 ≥0.95인 기존 키워드에 동의어(`keyword_aliases`)로
병합한다(그 병합 로직 자체는 `repository.py`에 있다). 표기 변형(조사·활용형)의 흡수는
형태소 분석 대신 매 검색의 LLM 키워드 추출과 임베딩 유사 키워드 제안이 담당한다.

`KeywordScore`/`score_keyword`는 `paper_keywords.score`(DESIGN.md §4) 산식
0.3×제목 등장 + 0.2×초록 등장 + 0.2×본문 등장 빈도(정규화) + 0.3×저자 지정
("Keywords:"/"CCS Concepts:" 블록에서 추출, `pipeline._extract_author_keywords`
참고)을 구현한다.
"""

import re
from dataclasses import dataclass


def normalize(kw: str) -> str:
    """키워드 표기를 정규화한다: 연속 공백 축약 + 대소문자 무시.

    이 키워드는 검색·저장 전 구간에서 "동일 개념"을 판정하는 기준 키가 되므로,
    예외로 파이프라인 전체를 막지 않고 항상 값을 반환하도록 방어한다(빈 입력은 빈 문자열).
    """
    return re.sub(r"\s+", " ", kw.strip().lower())


@dataclass(frozen=True)
class KeywordScore:
    """`paper_keywords.score` 산식의 가중치 컨테이너(DESIGN.md §4).

    기본값 0.3/0.2/0.2/0.3은 "제목·저자 지정 키워드가 가장 중요하고, 초록·본문
    등장은 비슷한 비중으로 본다"는 설계 결정을 반영한다. author_weight는 저자가
    "Keywords:"/"CCS Concepts:"로 직접 명시한 키워드에만 적용되는 가중치로,
    LLM이 title/abstract만 보고 독립적으로 그 키워드를 제안하지 못했더라도
    최소한의 점수를 보장해 완전히 묻히지 않게 한다.
    """

    title_weight: float = 0.3
    abstract_weight: float = 0.2
    body_weight: float = 0.2
    author_weight: float = 0.3

    def compute(
        self,
        keyword: str,
        *,
        title: str,
        abstract: str,
        body_frequency: int,
        max_body_frequency: int,
        is_author_keyword: bool = False,
    ) -> float:
        """키워드 하나의 논문 대표성 점수를 계산한다.

        제목/초록 등장과 저자 지정 여부는 있다/없다(0 또는 1)만 보고, 본문 등장은
        이 논문 내에서 가장 많이 등장한 키워드 빈도(max_body_frequency) 대비 상대
        빈도로 정규화해 단락 수가 많은 논문에 유리해지지 않게 한다.
        """
        normalized_keyword = normalize(keyword)
        title_hit = 1.0 if normalized_keyword and normalized_keyword in normalize(title) else 0.0
        abstract_hit = 1.0 if normalized_keyword and normalized_keyword in normalize(abstract) else 0.0
        body_norm = body_frequency / max_body_frequency if max_body_frequency > 0 else 0.0
        return (
            self.title_weight * title_hit
            + self.abstract_weight * abstract_hit
            + self.body_weight * body_norm
            + self.author_weight * (1.0 if is_author_keyword else 0.0)
        )


def score_keyword(
    keyword: str,
    *,
    title: str,
    abstract: str,
    body_frequency: int,
    max_body_frequency: int,
    is_author_keyword: bool = False,
) -> float:
    """`KeywordScore`의 기본 가중치로 점수를 계산하는 간단한 함수형 래퍼."""
    return KeywordScore().compute(
        keyword,
        title=title,
        abstract=abstract,
        body_frequency=body_frequency,
        max_body_frequency=max_body_frequency,
        is_author_keyword=is_author_keyword,
    )

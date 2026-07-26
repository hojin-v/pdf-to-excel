# pdf-to-excel

> 비정형 PDF 논문을 OCR·레이아웃 분석으로 **구조화**하고, 자연어 검색 결과를 **근거와 함께 엑셀**로
> 돌려주는 온프레미스 RAG 시스템. 외부 API 없이 폐쇄망에서 전부 동작한다.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL%2Bpgvector-4169E1?logo=postgresql&logoColor=white)
![On-prem](https://img.shields.io/badge/100%25-On--Premise-555)

---

## 개요

연구 현장의 논문 PDF는 구조와 품질이 제각각이라, 본문·표·참고문헌이 뒤섞인 채로는 검색에 바로
쓸 수 없다. 이 시스템은 그 정리를 자동화한다.

- **정리는 자동으로** — 전 페이지를 이미지화해 레이아웃·OCR·표구조를 검출하고, LLM으로 정제·요약·
  키워드까지 뽑아 PostgreSQL+pgvector에 적재한다.
- **검색은 근거와 함께** — 자연어 질의를 키워드로 해석해 정확 매칭하고, 대표·연관 논문마다 근거
  단락에 기반한 관련도 설명(RAG)을 생성해 함께 보여준다.
- **결과는 바로 활용** — 원문·요약·표·관련도 설명을 담은 엑셀(최대 9시트)로 내려받는다.
- **100% 온프레미스** — 레이아웃·OCR·임베딩·LLM·저장소가 전부 로컬. 런타임 외부 호출 0.

---

## 주요 기능

| 기능 | 설명 |
| --- | --- |
| 자동 구조화 | 디지털·스캔 무관하게 전 페이지 이미지화 → 레이아웃·OCR·표 구조 단일 경로 처리 |
| 반자동 검수 | PDF 위에 검출 영역을 겹쳐 표시, 신뢰도 낮은 블록만 사람이 교정 후 확정 적재 |
| 근거 기반 검색 | LLM 키워드 추출 → 정확 매칭 / 실패 시 임베딩 유사 키워드 Top-N 제안 |
| 관련도 설명 (RAG) | 대표·연관 논문마다 가장 가까운 근거 단락 1개로 "왜 관련 있는지" 생성 |
| 엑셀 산출물 | 검색 결과를 최대 9시트(요약·대표/연관·단락·표·관련도)로 고정 매핑해 자동 생성 |
| 결정적 파이프라인 | 모든 LLM 호출은 JSON 스키마 강제 · temperature 0 · 프롬프트/모델 해시 캐시 |

---

## 동작 흐름

**등록 · 검수**

```mermaid
flowchart LR
    A[PDF 업로드] --> B[페이지 이미지화]
    B --> C[레이아웃 검출<br/>PP-DocLayout]
    C --> D[OCR<br/>PP-OCRv5]
    D --> E[표 구조 인식]
    E --> F[검수 뷰어<br/>반자동 교정]
    F --> G[LLM 정제·요약·키워드<br/>Qwen2.5]
    G --> H[임베딩<br/>BGE-M3]
    H --> I[(PostgreSQL<br/>+ pgvector)]
```

**검색 · 반환**

```mermaid
flowchart LR
    Q[자연어 질의] --> K[LLM 키워드 추출]
    K --> M{정확 매칭?}
    M -- 성공 --> R[대표·연관 논문 선정]
    M -- 실패 --> S[유사 키워드 Top-N 제안<br/>임베딩 유사도]
    S --> R
    R --> G[관련도 설명 생성<br/>근거 단락 제한 RAG]
    G --> X[엑셀 다운로드<br/>최대 9시트]
```

---

## 시스템 구성

3계층 · 단일 Docker 이미지(`paperrag`)를 `ui · api · worker · embedder` 네 서비스가 공유한다.

| 계층 | 구성 | 역할 |
| --- | --- | --- |
| 클라이언트 | Streamlit UI · REST 클라이언트 | 등록·검수 화면, 자연어 검색 |
| 애플리케이션 | FastAPI (검색+검수 라우터) · Celery 워커 | 동기 API + 비동기 파이프라인(레이아웃·OCR·LLM·임베딩) |
| 저장·모델 서빙 | PostgreSQL+pgvector · Redis · Ollama · 임베딩 서버 | 정형·벡터 저장, 작업 큐/동시성 제어, LLM·임베딩 추론 |

비동기 적재는 API·검수 요청이 Redis 큐에 등록되면 워커가 받아 처리 후 PostgreSQL에 적재하는
경로로 돈다.

---

## 기술 스택

| 계층 | 기술 | 라이선스 |
| --- | --- | --- |
| 레이아웃·OCR·표 | PaddleOCR PP-StructureV3 (PP-DocLayout · PP-OCRv5 · SLANeXt) | Apache 2.0 |
| LLM | Qwen2.5-7B-Instruct (Ollama, Q4_K_M) | Apache 2.0 |
| 임베딩 | BGE-M3 (1024차원, 한·영 교차) | MIT / Apache |
| 저장소 | PostgreSQL + pgvector | PostgreSQL License |
| 서비스 | FastAPI · Celery · Streamlit | MIT / BSD / Apache |
| 큐·캐시 | Redis 7 | RSALv2 / SSPL ¹ |

> 애플리케이션·모델 계층은 상용 이용이 가능한 Apache·MIT·BSD·PostgreSQL 계열이다.
> ¹ Redis 7.4+는 source-available(RSALv2/SSPL) 라이선스다 — 내부 브로커·캐시 용도로만
> 쓰며, 완전 permissive가 필요하면 Valkey(BSD-3, drop-in)로 교체할 수 있다.

---

## 빠른 시작

전제: Docker, Python 3.12.

```bash
# 1. 스택 기동 (PostgreSQL+pgvector, Redis, Ollama, embedder, api, worker, ui)
cp .env.example .env
docker compose up -d

# 2. 스키마 적용
make migrate

# 3. 개발 환경 · 테스트
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

# 4. 실제 모델·DB·LLM 준비 상태 확인
python scripts/preflight.py
```

기동 후:

- 검색 UI — <http://localhost:8501>
- REST API — <http://localhost:8000> (헬스: `GET /health`)
- 검수 뷰어 — `http://localhost:8000/documents/{document_id}/viewer?editable=true`

---

## 사용법

**검색 (REST)**

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Structured Document Understanding"}'
# → status=matched, 대표/연관 논문 + 관련도 설명 + result_id
```

**엑셀 다운로드**

```bash
curl -OJ http://localhost:8000/result/{result_id}/excel
```

주요 설정은 모두 `.env`(→ `paperrag.config.Settings`)로 주입한다. 항목은 `.env.example` 참고.

---

## 프로젝트 구조

```
src/paperrag/
  collect/        논문 수집 (CC 라이선스 API)
  review/         검수 뷰어·레이아웃/OCR 파이프라인
  ingest/         정제·요약·키워드·임베딩 적재
  search/         검색 API·키워드 매칭·RAG 관련도 설명·엑셀
  embed/          임베딩 추론 서버
  worker/         Celery 비동기 워커
  eval/           OCR·레이아웃 평가
  ui/             Streamlit 검색 UI
db/migrations/    번호순 SQL 마이그레이션
scripts/          운영·평가·모델 다운로드 유틸
tests/            오프라인 실행 가능한 pytest (외부 서비스는 페이크/목)
```

---

## 라이선스

채택한 오픈소스 모델·라이브러리는 각자의 라이선스(위 [기술 스택](#기술-스택) 표)를 따르며, 모두
상용 이용이 가능한 계열만 골랐다. CC BY-NC·GPL·AGPL 계열(LayoutLMv3·Surya·MinerU 등)은 배제했다.

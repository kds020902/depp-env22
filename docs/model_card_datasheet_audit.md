# Model Card · Datasheets · 사용성(UX) 평가 보고서 (TV-14)

코드 품질(ISO/IEC 25010, OWASP, PEP 8, WCAG), ML Test Score(`docs/ml_test_score.md`), 모델 품질 실측과 겹치지 않는 **문서화·데이터 투명성·웹 사용성** 공식 기준 3가지를 `depp-env22`(TV-14)에 적용한 결과다. 정식 외부 인증이 아닌 공개 표준 체크리스트 기반 내부 점검이다.

---

## 1. Model Cards for Model Reporting (Mitchell 외, 2019)

| 표준 섹션 | 판정 | 근거 및 소견 |
|---|---|---|
| **1. Model Details** | ⚠️ 부분 충족 | 아키텍처(EfficientNet-B0 + ViT-B-16 DataComp-XL CLIP 2-head), 시드, SHA-256 해시, 하이퍼파라미터가 `results/baseline/tv14.json`에 기록됨. **보완:** 저장소 최상위 `LICENSE` 파일 부재; `README.md` 소제목(25행 `TV-13`)과 버전 표(73~87행)에 TV-14 미반영. |
| **2. Intended Use** | ✅ 충족 | 8종 채소 단일 사진 판별(학생 프로젝트) 및 "먹어도 되는지 판단하지 않음" 범위 밖 사용 명시(`app.py`, `README.md`). |
| **3. Factors** | ✅ 우수 | 워터마크 단축키, 흙 묻은 감자, 밭/부엌 도메인 차이, 224px 미만 저해상도 썸네일 등 성능 영향 요인을 실험으로 분석함. |
| **4. Metrics** | ⚠️ 부분 충족 | 정확도, Macro-F1, 비정상 검출률, 상함→정상 오판률, 보류율, ECE(0.033)까지 다각도로 측정. **보완:** `README.md` 41행의 "실수의 무게(상함→정상 치명 오답 허용 상한)" 미결정. |
| **5. Evaluation Data** | ✅ 우수 | 학습 동일 출처(Test 300), 개발 자료(969장), 블라인드 시험지(T3/T8/T9)를 구분하고 재사용 여부를 명시함. |
| **6. Training Data** | ⚠️ 부분 충족 | 5종 1,860장 및 CLIP 추가 학습 출처는 `dataset/README.md`, `data_sources.md`에 상세 기록. **보완:** TV-14에 추가된 **대파 130장(상한 68·정상 62)** 출처·라이선스 요약이 `data_sources.md`에 빠져 있음. |
| **7. Quantitative Analyses** | ✅ 우수 | 채소별·출처별 편차(Valid 96.3% vs 웹 84.0%)와 취약 구간(상한 고구마, 대파 높은 보류율)을 숨기지 않고 공개함. |
| **8. Ethical Considerations** | ⚠️ 부분 충족 | 식품 안전 면책과 업로드 임시 파일의 주기적 정리(`delete_cache=(600, 600)`: 600초마다 600초 지난 파일, 정확한 삭제 시점 보장 아님)는 명시됨. **보완:** 웹 수집 사진의 비상업 연구 한계·저작권 안내와 업로드 이미지 EXIF 메타데이터 처리 방침을 한곳에 정리하면 좋음. |
| **9. Caveats & Recommendations** | ✅ 우수 | `app.py` 한계 안내, `docs/deploy.md`, `README.md`에 한계와 촬영 권고가 일관되게 적혀 있음. (단 `docs/deploy.md` 48행의 "ZeroGPU 미확인" 옛 문구 갱신 필요.) |

---

## 2. Datasheets for Datasets (Gebru 외, 2021)

| 표준 영역 | 판정 | 근거 및 소견 |
|---|---|---|
| **1. Motivation** | ✅ 충족 | 구축 목적(채소 종류·신선도 판별)과 학생 프로젝트 성격이 `dataset/README.md`, `README.md`에 명확함. |
| **2. Composition** | ✅ 최상 | 분할·클래스별 수량표, 97% 단일 Kaggle 출처 편향(`data_sources.md` 51행), 224px 미만 썸네일 비율(447/1,200장)까지 투명하게 공개. |
| **3. Collection Process** | ✅ 최상 | pHash/dHash + 8방향 ResNet18 + ORB/RANSAC + 눈 검수 JSON(`dataset/review/`) + 촬영 세션 분리까지 데이터 누수 방지 수준이 매우 높음. |
| **4. Preprocessing / Labeling** | ✅ 우수 | `frame_cropped`, EXIF 회전 보정, 채소별 정상/비정상 라벨링·제외 기준이 `dataset/README.md` 85~98행에 문서화됨. |
| **5. Uses** | ✅ 충족 | 분할별 용도(Train/Valid/Test)와 블라인드 해제 시점(Test 300 등)을 명시함. |
| **6. Distribution** | ⚠️ 부분 충족 | Kaggle/Zenodo/Mendeley 라이선스는 `data_sources.md`에 정리됨. **보완:** TV-14 대파 130장(개인 블로그·iNaturalist 등)의 저작권 구분과 git 미포함 사유를 `data_sources.md`에 추가 필요. |
| **7. Maintenance** | ❌ 미흡 | 데이터셋 오류 수정·외부 이미지 삭제 요청(takedown) 절차 및 관리 연락처가 문서에 없음. |

---

## 3. 사용성 평가 — Nielsen's 10 Usability Heuristics (NN/g)

| 상태 | 항목 | 근거 |
|---|---|---|
| ✅ 통과 (7) | #1 상태 가시성, #2 현실 일치, #3 사용자 제어, #5 오류 예방, #8 미니멀 디자인, #9 오류 진단·복구, #10 도움말 | 준비→판정 중→결과/오류 상태 전환, 20MB·40MP·JPG/PNG 사전 검사, 입력/추론 오류 분리 + `recover()` 잠금 해제, 판정 기준 아코디언(`app.py`, `web.css`). |
| ⚠️ 개선 여지 (3) | **#4 일관성·시각 피드백** | `#photo-verdict` 결과 카드가 정상·비정상·판단 보류 모두 같은 연초록 배경이라 상태 구분이 텍스트에만 의존함 → 상태별 테두리/배지 색 분리 권장. |
| | **#6 기억보다 직관** | 처음 방문한 사람이 바로 눌러 볼 체험용 샘플 사진(`gr.Examples`)이 없음 → 오이·감자·대파 예시 2~3장 제공 권장. |
| | **#7 유연성·효율성** | 로그인하지 않은 사람이 ZeroGPU 무료 한도에 걸렸을 때 일반 실패 문구만 표시됨 → 한도 초과 시 재시도·로그인 안내 분기 권장. |

---

## 우선 보완 체크리스트 (문서·UX 중심)

1. **`data_sources.md` 보강:** TV-14 대파 130장의 출처·라이선스 요약과 외부 이미지 삭제 요청 안내(Maintenance) 추가.
2. **`README.md` · `docs/deploy.md` 동기화:** `README.md` 소제목/버전 표에 TV-14 반영, `docs/deploy.md` ZeroGPU 확인 완료 및 대파 스모크 테스트 항목 추가.
3. **저장소 `LICENSE` 파일 추가:** 코드 라이선스 명시(외부 모델 가중치 라이선스는 별도 고지).
4. **웹 UX 2차 개선(선택):** 결과 카드 상태별 컬러 구분 + `gr.Examples` 샘플 사진 2~3장.

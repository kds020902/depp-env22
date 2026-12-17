# 결과 기록

| 폴더 | 내용 |
|---|---|
| [scorecard](scorecard/README.md) | 성적표: 대표 성능(T3)과 오류 종류별 비율 |
| [baseline](baseline/README.md) | 기준 모델 기록(TV-12, TV-13, TV-14): 파일 해시, 설정, 판정 기준, 개발 사진에서의 답 |
| blind_tests | 처음 보는 사진으로 한 번만 채점한 시험 T3 ~ T9와 직접 모은 사진 시험(`user_photos_2`). 폴더마다 규칙(`RULES.md`), 사진 목록, 채점 기록이 있다 |
| model_versions | 모델 구성별 평가 기록: `6class`(1차, 3종), `10class`(5종), `16class`(8종) |
| criteria | 평가 기준 점검에 쓴 측정값(`measurements.json`) |

- 시험지 목록과 채점 기록은 SHA-256으로 봉인돼 있어 내용을 고치지 않는다. 2026-12-17에 위치만 옮겼다.
- 예전 경로와 지금 경로의 대응은 [실험 색인](../experiments/README.md#예전-경로-찾기)에 있다.

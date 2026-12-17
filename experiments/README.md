# 실험 색인

실험 폴더 25개를 주제 네 묶음으로 정리했다. 폴더마다 계획(PREREG)과 결과가 README에 있다.
채택된 것은 `model.pth`의 버전(TV)을 올렸다(맨 위 [README](../README.md)의 버전 표).

| 묶음 | 폴더 수 | 채택된 버전 |
|---|---:|---|
| [clip_judgement](#clip_judgement--거르기와-clip-판정-구조) | 10 | TV-5, TV-6, TV-7, TV-8, TV-12 |
| [vegetable_expansion](#vegetable_expansion--채소-종류-늘리기) | 3 | TV-9, TV-10, TV-14 |
| [hard_cases](#hard_cases--자주-틀리는-사진) | 10 | TV-13 |
| [evaluation_and_data](#evaluation_and_data--평가와-데이터-품질) | 2 | TV-11 |
| [shared_tools](shared_tools/README.md) | 스크립트 1개 | 여러 실험이 함께 쓰는 특징 추출 스크립트 |

- 2026-11-24에 발표 준비로 폴더를 정리했다. 채택하지 않았고 지금 코드가 읽지 않는 실험 폴더 23개를 지웠다. 무엇을 했고 어떤 결과였는지는 아래 "지운 기록"에 한 줄씩 남겼다.
- 지운 폴더의 전체 내용은 커밋 `73b30d6`에 있다(`git checkout 73b30d6 -- experiments/폴더이름`으로 꺼낼 수 있다).

**스크립트를 다시 돌리려면:**
- 사진은 라이선스 때문에 저장소 밖 작업 폴더에 있다.
- 그 폴더를 환경변수 `DEPP_WORK`로 알려 준다(예: `DEPP_WORK=/data/depp_work python experiments/.../evaluate.py`).
- 사진 출처와 받는 방법은 [data_sources.md](../data_sources.md)에 있다.
- 남은 스크립트 중 일부는 지운 폴더의 파일을 읽는다. 그런 스크립트는 위 커밋에서 그 폴더를 꺼내야 돈다.

**저장소 밖 자료가 필요한 스크립트:** 사진과 예전 가중치는 라이선스와 용량 때문에 저장소에 없다. 아래 스크립트는 그 자료가 있어야 돈다. 자료가 없어도 결과 파일(`result.json`, 채점 기록)은 저장소에 있어 수치를 확인할 수 있다.

| 스크립트 | 저장소 밖에서 필요한 것 | 실행 조건 |
|---|---|---|
| `DEPP_WORK`를 읽는 스크립트(35개) | 작업 폴더의 사진과 중간 파일 | 환경변수 `DEPP_WORK`에 작업 폴더 경로 |
| `vegetable_expansion/greenonion_condition/trial1/make_list.py`, `trial3/make_list.py`, `trial3/integrity.py` | 대파 수집 폴더와 직접 모은 대파 사진(`green_onion_dataset/.../final_dataset`) | 두 폴더가 `D:/AI` 아래에 있어야 한다(경로가 스크립트에 적혀 있음) |
| `vegetable_expansion/greenonion_condition/final_test/make_list.py`, `check.py` | 직접 모은 대파 사진의 최종 시험 묶음, 최종 시험 특징 파일(`final_test/features.npz`), TV-13의 `model.pth`, 3차 후보 `trial3/work/candidate.pth` | 사진은 `D:/AI` 아래. `model.pth`는 TV-13 것이어야 한다(SHA-256을 대조). 지금 `model.pth`(TV-14)로는 "PREREG의 모델이 아니다"로 멈춘다 |
| `hard_cases/potato_sweetpotato/trial1/make_split.py`, `trial1/run.py`, `trial2/run.py` | 감자·고구마 수집 폴더 `D:/AI/potato_sweetpotato_collection` | 지금 `model.pth`(TV-14)의 SHA-256을 대조한다 |
| `evaluation_and_data/eight_by_30/run_v2.py` | 수집 폴더 `D:/AI/eight_by_30_collection`(새 사진의 특징 파일, TV-13 가중치 `tv13_model.pth`) | TV-13 가중치의 SHA-256을 대조한다 |

- 다른 컴퓨터에서 돌리려면 스크립트 위쪽의 `ROOT`, `COL`, `DATASET` 경로를 자료를 둔 곳으로 바꾼다. 기록된 결과를 만든 실행은 위 경로에서 했다.
- 예전 버전의 `model.pth`는 맨 위 README 버전 표의 커밋에서 꺼낸다.
- 사진에서 특징을 뽑는 방법은 [shared_tools](shared_tools/README.md)에 있다.

## clip_judgement — 거르기와 CLIP 판정 구조

"다섯 채소가 아님"을 거르는 기준과, 채소 모델과 CLIP을 합쳐 답을 내는 구조를 다룬 실험이다.

| 폴더 | 한 것 | 결과 |
|---|---|---|
| [real_scene_threshold](clip_judgement/real_scene_threshold/README.md) | 거르기 기준을 실제 장면 채소로 다시 맞춤 | 채택 TV-5 |
| [clip_classifier](clip_judgement/clip_classifier/README.md) | CLIP 특징 분류기를 채소 모델과 함께 씀 | 채택 TV-6 |
| [not_five_class](clip_judgement/not_five_class/README.md) | CLIP 분류기에 "다섯 채소가 아님"을 직접 가르침 | 채택 TV-7 |
| [clip_only_reject](clip_judgement/clip_only_reject/README.md) | 거르기를 CLIP 기준 하나로 | 채택 TV-8 |
| [zero_shot_reject](clip_judgement/zero_shot_reject/README.md) | CLIP 글 설명으로 거르기 보강 | 채택 TV-12 |
| [clip_gate](clip_judgement/clip_gate/README.md) | CLIP 문지기("다섯 채소인가?"만 묻기) | 채택 안 함 |
| [improve_without_photos](clip_judgement/improve_without_photos/README.md) | 글 설명 점수 섞기, 조각 보기, 판단 보류 | 2·3 채택 안 함, 판단 보류는 predict.py 기본값으로 반영 |
| [bigger_eye](clip_judgement/bigger_eye/README.md) | CLIP 자리에 더 좋은 이미지 모델 넣기 (B급 2개, L급 1개) | 반영 안 함 (L1: 개발 +20, 블라인드 T5에서 다섯 채소 −3) |
| [feature_probe](clip_judgement/feature_probe/PREREG.md) | 두 번째 분류기가 쓰는 CLIP 특징만으로 헷갈리는 두 무리를 가를 수 있는지 확인 (사전 등록) | 측정만 함 (결과: `result.json`). 문서는 `PREREG.md` |
| [staged_ttv1](clip_judgement/staged_ttv1/README.md) | 교수님 피드백: 채소인가 → 종류 → 정상인가를 단계로 나눈 예시(TTV_1)를 한 번에 답하는 구조와 비교 | 채택 후보 아님 (개발 사진: 827 대 833/969, 상한 고구마 17 대 16/25. 단계만 나눠서는 달라지지 않음) |

## vegetable_expansion — 채소 종류 늘리기

5종에서 8종(양파·고구마·대파)으로 늘리고 대파 상태 판정을 더한 실험이다.

| 폴더 | 한 것 | 결과 |
|---|---|---|
| [new_vegetables](vegetable_expansion/new_vegetables/README.md) | 양파·고구마·대파 추가(8종), 글 설명 섞기 | 채택 TV-9, TV-10 |
| [no_greenonion](vegetable_expansion/no_greenonion/README.md) | 대파 없애기(8종 → 7종, 직접 내린 결정) | 반영 안 함 (개발: 대파 94% 거름, T6: 거르기 −4) |
| [greenonion_condition](vegetable_expansion/greenonion_condition/README.md) | 대파 정상·비정상 판정 추가 (상한 대파 사진 수집, 1~3차 시도, 최종 시험) | **채택 (TV-14)**: 3차(`trial3`)의 두 번째 분류기 |

## hard_cases — 자주 틀리는 사진

흙 묻은 감자, 감자와 고구마의 혼동, 살짝 상한 토마토처럼 오답이 몰린 유형을 다룬 실험이다.

| 폴더 | 한 것 | 결과 |
|---|---|---|
| [potato_check](hard_cases/potato_check/README.md) | 흙 묻은 감자: "상한 감자" 답만 CLIP 분류기에 다시 묻기 (PC1, 기준 0.5) | **채택 (TV-13)**: T9에서 조건 모두 충족 (흙 묻은 정상 감자 12 → 18/30장, 상한 감자 30/30 그대로, 전체 59 → 65/89장) |
| [potato_field](hard_cases/potato_field/) | 밭 감자 사진 모으기 (iNaturalist, Wikimedia Commons) | 목록과 라벨만 있음 |
| [potato_sweetpotato](hard_cases/potato_sweetpotato/) | 감자·고구마 혼동 줄이기 (1차: 새 사진으로 재학습, 2차: 감자·고구마 판별기 추가) | 반영 안 함 (1·2차 모두 조건 미달, TV-14 유지) |
| [root_and_tomato](hard_cases/root_and_tomato/README.md) | 흙 묻은 감자·고구마·양파·대파 vs 썩은 것, 살짝 상한 토마토: 새 사진으로 분류기 다시 학습 (R1·R2) | 반영 안 함 (정상 감자 45% → 60%, 상한 토마토 +1장, 상한 과일 거름 −5·예전→새 채소 +2로 조건 실패, T6 안 엶) |
| [tomato_crops](hard_cases/tomato_crops/README.md) | 살짝 상한 토마토: "정상 토마토" 답만 조각 5개로 다시 보기 | 반영 안 함 (개발: 상한 토마토 57% → 86%, T6·T7: 바뀐 답 0장, TV-12가 이미 100%·88%) |
| [sweetpotato_more](hard_cases/sweetpotato_more/README.md) | 고구마 사진 더 모으기 (iNaturalist): 정상 208, 비정상 80 | 목록만 있음. 아직 어디에도 쓰지 않음 |
| [sweetpotato_photos](hard_cases/sweetpotato_photos/README.md) | 상한 고구마 학습 사진 21장 추가 (새 채소 분류기만 다시 학습, SP1) | 반영 안 함 (개발: 감자를 고구마로 답함 2 → 5장, 다섯 채소 −3장. T9는 열지 않음) |
| [sweetpotato_prompts](hard_cases/sweetpotato_prompts/README.md) | 감자·고구마 글 설명 문구만 바꾸기(이름만 / 사진 문맥 / 보이는 특징) | 반영 안 함 (개발: 상한 고구마 25장 중 21 → 19~22장, 조건 +2장 미달) |
| [label_repair](hard_cases/label_repair/README.md) | 새 고구마 사진을 배우면서 예전 판정 경계를 지키는 분류기 보정 (후보 C1·C4·C16) | 반영 안 함 (세 후보 모두 조건 실패, 개발 사진 869 → 846~868/969) |
| [t10_split](hard_cases/t10_split/) | 고구마 추가 사진의 학습·시험(T10·T11) 분할과 누수 점검 | 분할 목록과 점검 기록 (`CHECKS.md`) |

## evaluation_and_data — 평가와 데이터 품질

워터마크 지름길 줄이기와 내부 참고 평가다. `watermark/common.py`는 여러 실험이 함께 쓰는 공통 코드다.

| 폴더 | 한 것 | 결과 |
|---|---|---|
| [watermark](evaluation_and_data/watermark/README.md) | 워터마크 지름길 줄이기(가짜 워터마크로 재학습) | 채택 TV-11 |
| [eight_by_30](evaluation_and_data/eight_by_30/README.md) | 8종 × 30장 내부 참고 평가 (TV-13, TV-14) | TV-14: 207/240장. 개발 사진이 섞여 있어 독립 시험 성적이 아님 |

## 예전 경로 찾기

2026-12-17에 폴더를 묶었다. 파일 내용은 그대로이고 위치만 바뀌었다.
- 예전 경로 `experiments/<폴더>`는 `experiments/<묶음>/<폴더>`다. 묶음은 위 표에서 찾는다.
- `results/t3_test` ~ `t9_test`, `user_photos_2`는 `results/blind_tests/` 아래로, `results/6class`·`10class`·`16class`는 `results/model_versions/` 아래로 옮겼다.
- `results/baseline/tv12*.json`·`tv13*.json`과 각 실험의 `result.json` 같은 **그때의 기록 파일은 고치지 않았다.** 그 안에 적힌 경로는 기록 당시의 경로다.
- 이 커밋보다 앞선 커밋을 꺼내면 예전 경로 그대로다.

## 지운 기록 (폴더 없음, 커밋 `73b30d6`에 있음)

| 이름 | 한 것 | 결과 |
|---|---|---|
| fusion_weight | 두 모델을 합치는 비중 다시 정하기 | 채택 안 함 |
| tta | 뒤집기 평균(TTA) | 채택 안 함 |
| posthoc_literature | 논문 방법을 재학습 없이 적용 | 채택 안 함 |
| shape_and_parts | Test 오류 두 종류 고치기: 종류는 CLIP 글로(A), 상한 조각이면 보류(B) | 둘 다 반영 안 함 (A −2, B는 오답 2장 잡고 맞는 답 16장 보류) |
| dirty_potato | 흙 묻은 감자: 예전 후보 P1을 T3·T4까지 넣어 다시 확인 | 개발 기준 통과(정상 감자 35 → 44/60). 작업 폴더를 잃어 P1을 다시 만들 수 없어 root_and_tomato로 이어짐 |
| sharper_eye | 채소 모델을 320픽셀로 다시 학습 | 반영 안 함 (상한 토마토 −1, 상한 감자 악화) |
| reject_by_bigger_eye | 큰 이미지 모델로 과일 거르기 | 보류 (계획만) |
| 10class_tuning | 10개 클래스 모델 추가 학습 | 채택 안 함 |
| more_data | 학습 데이터 크게 늘리기 | 채택 안 함 |
| pepper_web | 피망 웹 사진 추가 | 채택 안 함 |
| partial_rot | 일부만 상한 채소 잡기 | 추가 실험 |
| field_tomato | 밭 토마토 사진 추가 학습 | 추가 실험 |
| rotten_phone | 휴대폰으로 찍은 정상·상한 사진 추가 | 채택 안 함 |
| fix_carrot_cucumber | 흙 묻은 당근·쪼그라든 오이 오답 고치기 | 채택 안 함 |
| asian_cucumber | 아시아 오이로 학습하기 | 채택 안 함 (사진은 이후 학습에 포함) |
| clip_head_more_data | CLIP 분류기를 더 다양한 사진으로 재학습 | 채택 안 함 (1장 차이) |
| weak_spots | 약점 사진으로 CLIP 분류기 재학습 | 채택 안 함 |
| t3_weak_spots | T3에서 보인 약점 고치기(후보 6개) | 채택 안 함 |
| balanced_clip_head | 정상:상함 1:1로 사진 수 맞추기 | 채택 안 함 (점수 그대로) |
| fruit_other | 과일을 "기타" 클래스로 학습 | 채택 안 함 |
| fruit_gate | 과일 판별 모델을 앞에 따로 두기 | 채택 안 함 |
| fruit_farm_tomato | 농가 토마토와 상한 과일 가르치기 | 채택 안 함 |
| session_overlap | Train–Test 같은 촬영 세션 겹침 측정 | 측정 (Test 해석에 반영) |

## 실험들에서 반복해서 나온 교훈
- **웹 사진을 더 넣는 것은 거의 효과가 없었다:** more_data, pepper_web, weak_spots, t3_weak_spots, balanced_clip_head 모두 같았다.
- **채소 모델을 인터넷 사진으로 다시 학습하면 밭·휴대폰 사진이 떨어졌다(세 번):** 개선은 주로 CLIP 쪽 판정 구조에서 나왔다.
- **상한 과일을 "채소 아님"으로 가르치면 진짜 상한 채소도 같이 거른다(두 번).**
- **Test 300과 새 인터넷 241은 여러 번 썼다:** 실제 성능은 처음 보는 시험지(T3)로 본다([results/scorecard](../results/scorecard/README.md)).

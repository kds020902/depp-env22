# 기준 모델 기록

| 파일 | 내용 |
|---|---|
| `tv14.json` | 지금 `model.pth`(TV-14)의 기록: 파일 해시, 분할, 시드, 설정, 판정 기준, 지표. `python tools/baseline_card.py`가 만들고 테스트가 확인한다 |
| `tv14_dev.json` | 개발 사진 1,935장에서 TV-14의 답. `python tools/compare_on_dev.py results/baseline/tv14_dev.json`. 테스트가 다시 계산해 같은지 확인한다 |
| `tv13.json`, `tv13_dev.json` | TV-13일 때의 기록과 개발 사진에서의 답(2026-11-24 ~ 11-28). 더 고치지 않는다 |
| `tv12.json` | TV-12일 때의 기록(2026-11-22 ~ 11-23). 그때의 `model.pth` 해시가 들어 있다. 더 고치지 않는다 |
| `tv12_dev.json` | 개발 사진에서 TV-12의 답 |

- TV-14는 TV-13에서 두 번째 CLIP 분류기만 바꿨다(대파 정상·비정상 판정, `experiments/vegetable_expansion/greenonion_condition/trial3`). 채소 모델, 첫 번째 CLIP 분류기, 감자 재확인이 TV-13 기록과 같은 것을 테스트가 확인한다.
- TV-13은 TV-12와 가중치가 같다. 체크포인트에 `potato_check`가 더 있다(`experiments/hard_cases/potato_check`).
- TV-12의 가중치 파일은 커밋 `9ebb286` ~ TV-13 채택 커밋 직전의 `model.pth`다.
- 2026-12-17에 실험·결과 폴더를 묶었다. `tv12*.json`·`tv13*.json`은 그때의 기록이라 고치지 않았고, 그 안의 경로는 기록 당시의 경로다([대응](../../experiments/README.md#예전-경로-찾기)). `tv14.json`과 `tv14_dev.json`은 `tools/baseline_card.py`, `tools/compare_on_dev.py`로 다시 만들어 경로만 바뀌었다(해시와 모델의 답은 그대로).

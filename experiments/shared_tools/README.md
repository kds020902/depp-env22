# shared_tools — 여러 실험이 함께 쓰는 스크립트

| 파일 | 내용 |
|---|---|
| `features_from_folder.py` | 목록(CSV)에 적힌 사진에서 모델 입력(CLIP 특징, 채소 모델 출력)을 뽑아 `.npz`로 저장한다. 사진을 옮기지 않고 특징만 올릴 때 쓴다 |

**이 스크립트는 한 글자도 고치지 않는다.**
- 대파 실험의 특징 파일(`vegetable_expansion/greenonion_condition/trial3/features.npz`)에 이 스크립트의 SHA-256이 기록돼 있다.
- `greenonion_condition/final_test/check.py`와 `trial3/integrity.py`가 그 값과 지금 파일을 대조한다. 내용이 바뀌면 "이 추출기로 만든 특징이 아니다"로 실패한다.
- 그래서 2026-12-17에 폴더를 묶을 때 내용은 그대로 두고 위치만 `experiments/sweetpotato_more/`에서 여기로 옮겼다. 파일 맨 위 사용법에 적힌 경로는 예전 경로다. 지금은 아래처럼 실행한다.

```
python experiments/shared_tools/features_from_folder.py LIST.csv PHOTO_ROOT OUT.npz [--small FOLDER]
```

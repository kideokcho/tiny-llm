# 작은 GPT 만져보기

브라우저에서 진짜 작은 GPT(12만 파라미터)를 돌리며 토큰화, 임베딩, 어텐션, 층, 샘플링을 직접 바꿔 보는 페이지입니다.

- `index.html`: 페이지
- `gpt.js`: 토크나이저와 순전파 전체 (라이브러리 없음)
- `corpus.py`: 규칙으로 만드는 짧은 영어 동화
- `train.py`: 학습. `pip install "jax[cpu]"` 후 `python train.py` (4코어 CPU에서 약 6분)
- `model.json`: 학습된 가중치

보기: 이 폴더에서 `python -m http.server`를 실행하고 http://localhost:8000 을 엽니다.

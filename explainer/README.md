# 만져 보며 이해하는 GPT

브라우저에서 진짜로 계산하는 페이지 두 개입니다.

- `index.html` **작은 GPT 만져보기**: 글이 토큰이 되고 다음 토큰이 뽑히기까지
- `internals.html` **GPT 속 뜯어보기**: 부품과 파라미터 수, 가중치 바꾸기, 활성화 함수, 정규화, 잔차 연결, 설계 비교

보기: 이 폴더에서 `python -m http.server`를 실행하고 http://localhost:8000 또는 http://localhost:8000/internals.html 을 엽니다.

## 파일

- `gpt.js`: 토크나이저와 순전파 전체 (라이브러리 없음)
- `net.js`: 파라미터 수 계산과, 역전파까지 직접 짠 작은 신경망
- `corpus.py`: 규칙으로 만드는 짧은 영어 동화
- `train.py`: 페이지에 쓰는 모델(파라미터 121,344개) 학습. 결과는 `model.json`
- `ablate.py`: 설계를 하나씩 바꾼 GPT 19종 학습. 결과는 `runs.json`

다시 학습하려면 `pip install "jax[cpu]"` 후 `python train.py`를 실행합니다(4코어 CPU에서 약 6분). 비교 실험은 `python ablate.py run 0 1`과 `python ablate.py merge`이고, 네 부분으로 나눠 동시에 돌려도 약 30분 걸립니다.

# tiny LLM 학습 계획

LLM이 어떻게 동작하는지 이해한 뒤, 그럴듯한 글을 쓰는 작은 모델을 직접 만듭니다. 영어가 기본이고 한국어도 지원하면 더 좋습니다.

마지막 갱신: 2026-12-25

## 출발점

- Python은 써 봤고 PyTorch는 처음. 신경망은 역전파 같은 기본 원리를 아는 정도
- 학습용 PC: i5-13600K, RTX 3080 Ti (12GB), RAM 32GB
- 보조: MacBook Pro 13 M2 (8GB)
- 함께 볼 영상: Andrej Karpathy, [Let's build GPT](https://karpathy.ai/zero-to-hero.html)

## 단계

### 1. 만져 보며 원리 이해하기 (진행 중)

- [x] 작은 GPT 만져보기: 글이 토큰이 되고 다음 토큰이 뽑히기까지 ([explainer/index.html](explainer/index.html))
- [ ] GPT 속 뜯어보기: 부품과 파라미터 수, 활성화 함수, 정규화, 잔차 연결 ([explainer/internals.html](explainer/internals.html))
- [ ] 두 페이지를 써 보고 헷갈리는 점 정리하기

### 2. 작은 GPT 직접 짜기

- [x] PyTorch 입문 자료 만들기: 노트북 4개 ([pytorch-primer/README.md](pytorch-primer/README.md), [PR 1](https://github.com/kideokcho/tiny-llm/pull/1)을 merge하면 열립니다)
- [ ] 입문 자료 따라 하기
- [ ] Karpathy 영상을 보며 작은 GPT를 직접 작성하기

### 3. 그럴듯한 영어 글을 쓰는 모델 학습하기

- [ ] TinyStories 데이터와 토크나이저 준비하기
- [ ] 3080 Ti에서 짧은 시험 학습으로 모델 크기와 시간 정하기
- [ ] 본 학습을 하고 글을 생성해 보기

### 4. 한국어 추가하기

- [ ] 한국어 동화 데이터의 품질과 라이선스 확인하기
- [ ] 두 언어용 토크나이저를 만들어 다시 학습하기

## 결정과 배운 점

- 2026-12-25: 원리 이해가 먼저, 글쓰기 모델은 그다음. 자료는 모두 이 저장소에 파일로 남긴다.
- 2026-12-25: 사용자 눈높이의 페이지만으로는 부족해, 모델 내부(층, 파라미터, 활성화 함수)를 다루는 자료를 1단계에 추가했다.
- 2026-12-25: 2층짜리 모델은 "red 다음에 올 물건"은 60문제 중 60개를 맞혔지만, 거꾸로 "The ball is" 다음의 색은 찍는 수준이었다. 학습 글과 시작값을 바꿔도 해결되지 않았다.

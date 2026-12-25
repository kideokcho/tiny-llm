# PyTorch 입문

Karpathy의 [Let's build GPT](https://karpathy.ai/zero-to-hero.html) 영상을 따라 하기 전에 볼 짧은 노트북 4개입니다. Python은 써 봤고 역전파의 원리는 알지만 PyTorch는 처음인 사람을 기준으로 썼습니다.

| 노트북 | 배우는 것 |
|---|---|
| [1. 텐서](01_tensors.ipynb) | 모양 `(B, T, C)`, `view`와 `transpose`, 브로드캐스팅, 행렬 곱 |
| [2. 자동 미분](02_autograd.ipynb) | 손으로 구한 기울기와 비교, 직선 학습, 학습률 |
| [3. 신경망과 학습 루프](03_training_loop.ipynb) | `nn.Module`, cross entropy, `optimizer`, 활성화 함수를 빼면 생기는 일 |
| [4. GPT 영상 준비](04_ready_for_gpt.ipynb) | `Embedding`, `get_batch`, `masked_fill`, `multinomial`, `register_buffer` |

순서대로 보세요. 연습 문제에는 자동 채점(`⬜` → `✅`)과 접어 둔 정답이 있습니다. 모두 작은 예제라 GPU 없이도 됩니다.

## 설치 없이 열기 (Google Colab)

[Colab](https://colab.research.google.com)에서 **파일 > 노트 열기 > GitHub**를 고르고 `kideokcho/tiny-llm`을 입력한 뒤 노트북을 선택합니다. PyTorch가 이미 설치되어 있습니다.

## 내 컴퓨터에서 열기

Python 3.11 이상이 필요합니다. 이 폴더에서 실행하세요.

**1. 가상 환경 만들기**

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS, Linux
```

**2. PyTorch 설치**

```bash
# RTX 3080 Ti PC (Windows, Linux)
pip install torch --index-url https://download.pytorch.org/whl/cu132

# MacBook M2
pip install torch
```

Windows에서 `pip install torch`만 쓰면 GPU를 못 쓰는 버전이 설치되니 주의하세요. 위 주소가 안 되면 [공식 설치 페이지](https://pytorch.org/get-started/locally/)에서 명령을 고르고, 그래픽 드라이버도 최신으로 올려 주세요.

**3. 나머지 설치하고 열기**

```bash
pip install -r requirements.txt
jupyter lab
```

GPU가 잡혔는지는 1번 노트북 끝의 "GPU로 옮기기"에서 확인할 수 있습니다. PC는 `cuda`, MacBook은 `mps`가 나와야 합니다.

저장된 출력은 PyTorch 2.16.0, CPU에서 실행한 결과입니다. 장치나 버전이 다르면 숫자가 조금 다를 수 있습니다.

# 📈 대안 데이터 기반 씬파일러 신용평가(aCSS) 고도화

---

## 🌿 브랜치 규칙

> **main에서 직접 작업하지 않습니다.**
> 작업할 때는 main에서 새 브랜치를 만들어 진행해 주세요. 마지막에 최종적으로 merge하겠습니다!

### 브랜치 이름

`종류/작업내용` 형식으로, 영어 소문자와 하이픈(-)을 씁니다.

| 종류 | 용도 | 예시 |
|---|---|---|
| `feature/` | 새 기능 · 새 노트북 | `feature/column-selection` |
| `track1/` | 트랙1 실험 | `track1/ctgan-tstr` |
| `track2/` | 트랙2 실험 | `track2/tvae-augmentation` |
| `fix/` | 오류 수정 | `fix/zip-path` |
| `docs/` | 문서 · README · 발표 자료 | `docs/readme-update` |

### 작업 순서

```bash
# 1. main을 최신 상태로
git switch main
git pull origin main

# 2. 새 브랜치 만들고 이동
git switch -c track2/tvae-augmentation

# 3. 작업 후 커밋
git add 파일이름
git commit -m "exp: TVAE 증강 비율 10%→20% 실험"

# 4. 내 브랜치를 GitHub에 올리기
git push -u origin track2/tvae-augmentation
```

5. GitHub에서 **Pull Request**를 만들고, 무엇을 했는지 간단히 적어 주세요.
6. 최종 merge는 한 번에 진행합니다.

### 주의 사항

- 작업 시작 전에 항상 `git pull origin main`으로 최신 상태를 받아 주세요.
- **코랩 노트북은 두 사람이 같은 파일을 동시에 고치면 충돌이 나기 쉽습니다.** 다른 사람 노트북을 고칠 때는 복사본을 만들어 작업해 주세요.
- 100MB가 넘는 파일, 비밀번호·토큰이 들어간 파일은 올리지 않습니다.
- `git switch`는 Git 2.23 이상에서 쓸 수 있습니다. `git --version`으로 확인해 주세요.

---

## ✍️ 커밋 메시지 규칙

### 형식

```
종류: 무엇을 했는지 (한 줄, 50자 안팎)
```

- 한국어로, "~ 추가", "~ 수정"처럼 **무엇을 했는지** 씁니다.
- 한 커밋에는 한 가지 작업만 담습니다.

### 종류

| 종류 | 언제 | 예시 |
|---|---|---|
| `feat` | 새 노트북 · 새 코드 추가 | `feat: 칼럼 선택 최종 재현 노트북 추가` |
| `data` | 데이터 가공 · 칼럼 변경 | `data: 할부 추세를 기울기로 교체` |
| `exp` | 실험 실행 · 결과 추가 | `exp: 3개 모델 × 5회 SHAP 결과 추가` |
| `fix` | 오류 수정 | `fix: zip 경로를 변수로 분리` |
| `docs` | 문서 · README · 발표 자료 | `docs: 논문 리서치 정리 문서 추가` |
| `refactor` | 결과는 같고 코드만 정리 | `refactor: SHAP 반복 코드를 함수로 정리` |
| `chore` | 설정 · 기타 | `chore: .gitignore 추가` |

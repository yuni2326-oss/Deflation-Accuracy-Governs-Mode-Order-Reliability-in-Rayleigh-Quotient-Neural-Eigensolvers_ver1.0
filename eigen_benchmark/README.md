# eigen_benchmark — 논문2.CS 벤치마크 계산

Rayleigh-quotient 신경 고유치솔버의 **신뢰성과 오류귀속**을 재는 벤치마크의 계산 코드.

- 설계서: `docs/paper2-cs/2026-07-31-benchmark-recompute-design.md`
- 계획서(1단계): `docs/superpowers/plans/2026-07-31-eigen-benchmark-plan1-deterministic.md`
- 명세 정본: `paperA_CS_benchmark_v3.docx` (Computers & Structures 대상)

## 설계 계약

모든 기저와 솔버는 문제별 **단일 약형식에서 나온 이산 (K, M)만** 주고받는다.
그래서 오류 분해 e_total = e_model + e_approx + e_algebraic + e_optimization에서
**e_model은 설계상 0**이 되고, 남은 세 성분만 측정 대상이 된다.

- `problems/*`는 기저를 모른다. `bases/*`는 문제를 모른다.
- `metrics.py`·`conditioning.py`·`cost.py`는 순수함수(배열 in, 스칼라/딕트 out).
- 이 단계 코드는 numpy/scipy/mpmath만 쓴다. torch·GPU 없음(신경망 arm은 후속 계획).

## 실행

```bash
# 테스트 (117+건)
cd /home/super/project
PYTHONPATH=/home/super/project /home/super/equip-venv/bin/python -m pytest eigen_benchmark/tests -q

# 표 재생성 — 문제당 드라이버 하나가 그 문제의 모든 표를 만든다(§3.7)
for d in p1 p2 p3 p4; do
  PYTHONPATH=/home/super/project /home/super/equip-venv/bin/python -m eigen_benchmark.drivers.run_$d
done      # p2·p3는 mpmath 고정밀 근찾기 탓에 각각 수 분~20분
```

**논문 경계.** 이 패키지는 논문2 전용이며 `impeller_pinn`(논문1)을 **전혀 import하지 않는다**
(`tests/test_paper_boundary.py`가 회귀로 강제). P3는 회전스프링을 **generic 계면 벤치마크**로만
쓰고 손상 기전(균열 깊이 등)으로 파라미터화하지 않는다 — crack-depth fingerprint는 논문3 전유.

**무차원 규칙(2026-08-05).** 절대 치수·재료물성·주파수(Hz)를 쓰지 않는다. 결론이 전부
무차원량(Λ, e_λ, MAC, 주각, 조건수)이라 잃는 것이 없고, 절대치수가 있으면 시험문제가 논문1의
기계와 동일시된다(실제로 P1·P2·P4가 그 상태였다). 그래서 `sandwich_props`·`lambda_to_hz`·
`omega_scale`·`annulus_frequencies`를 제거했다 — 유효물성 같은 물리 모델링은 논문1 소유다.
P2는 a/b와 ν만으로 정해지고(b=1), P4는 L=E=ρ=1로 Ω²=ω²ρL²/E를 직접 낸다.
경계 정본: `docs/paper2-cs/2026-08-05-paper-scope-boundary.md`.

산출물은 `docs/_generated/data/paper2/`에 쓰인다(논문1 파일명과 충돌 방지용 하위 namespace).
각 드라이버가 `manifest_p{1,3}.json`에 git SHA·브랜치·라이브러리 버전·플랫폼·정밀도를 남긴다.

`main(outdir=..., quick=True)`는 축소격자로 도는 스모크 실행이며 테스트가 이걸 쓴다.

## 구현하며 확인된 수치 사실

계산을 신뢰하려면 아래가 우연이 아님을 알아야 한다. 전부 회귀 테스트로 고정돼 있다.

| 사실 | 근거 |
|---|---|
| `1 + cos β cosh β`는 β₁₀≈29.8에서 파멸적 상쇄 → **`cos β + sech β`를 쓴다** | mpmath dps=50 근과 상대 1e-14 일치 |
| **C¹ 전역기저는 P3에서 ⟦u′⟧≡0이라 k_θ 항이 소거** → DOF를 늘려도 스프링보가 아닌 **균일보** 극한으로 수렴 | ā=0.3에서 스프링 기준 대비 오차가 DOF 12→24 내내 6.3e-2로 평평 |
| 램프 강화함수는 broken form에서 굽힘에너지가 0 → **P1에 쓰면 힌지 기구**로 K가 특이 | 강화기저는 P3 전용 |
| 원시 단항식은 N≈16 이상에서 fp64 Cholesky 실패(Hilbert형 질량행렬) | 실패를 예외가 아닌 `cholesky_ok=False` + NaN으로 기록 |
| 정규직교화는 **가해성**은 구제하나 정확도는 완전히 구제하지 못함 | 부모기저 평가가 이미 fp64에서 rank를 잃기 때문 |
| 적분 Legendre 버블은 **L₂부터** 시작해야 함 | L₀·L₁은 3차 Hermite 보정을 빼면 항등적으로 0 → 영함수가 기저에 섞여 λ≈0 허위해 |
| 구적을 기저 조각경계에 정렬하지 않으면 강성을 과소평가 → **Ritz 상한 성질이 깨짐** | `Basis.breaks`로 자동 정렬, 오정렬은 대조군으로만 사용 |
| Gauss 점수 < 기저 자유도면 M이 구성상 rank 결손 | 구적차수 하한 = n_dof |
| 고정밀 풀이는 **조립에서 잃은 정보를 복원하지 못함** | fp64 Hilbert(14)는 정확산술에서 이미 양정부호가 아니라 mpmath Cholesky가 거부 → 일반 pencil 경로로 보고 |
| **C¹ 기저의 포화 간극이 정확히 1/k̂에 비례** | k̂ = 1/10/100/1000에서 2.108/0.2106/0.02105/0.002104 (비율 10.00) — e_approx 하한이 계면 유연도의 1차 효과와 같다 |
| fp64 함수를 mpmath로 정밀화할 수 없음 | 잔차가 1e-50에서 정체 → Bessel도 mpmath 점화식으로 **별도 고정밀 경로**를 구현해야 한다 |
| Q2 중간절점을 **등급 파라미터 중점**에 두면 사상 퇴화 | β≥2에서 변의 중앙 1/2 구간을 벗어나 야코비안이 비양수 → 꼭짓점만 등급배치, 중간절점은 기하학적 중점 |
| **과도 등급은 오히려 해롭다** | P4에서 β=5가 β=3보다 나쁘다(6/6 → 1/6 목표충족). 정확도는 등급보다 **세분 수준**이 좌우 |
| 거울대칭(Z₂)은 축퇴를 강제하지 않음 | 1차원 기약표현뿐 — 이중근은 C₄ᵥ 같은 비가환군의 성질. 올바른 귀결은 "각 모드가 대칭 또는 반대칭" |
| Bessel 4×4는 **열 스케일 정규화 필수** | I_m/K_m이 kb≈26에서 10¹¹배 격차 → 정규화 없이는 행렬식이 상쇄로 무의미 |

## 구성

| 경로 | 책임 |
|---|---|
| `quadrature.py` | 조각별 Gauss–Legendre(기저차수 p와 구적차수 n_q 분리) |
| `bases/base.py` | 기저 프로토콜(`eval`/`d1`/`d2`/`d1_jump`/`breaks`) + 좌표변환 래퍼 |
| `bases/monomial.py` | (i) 원시 단항식, (ii) 정규직교화 |
| `bases/recurrence.py` | (iii) shifted Legendre, (iv) 적분 Legendre, (v) Chebyshev |
| `bases/bspline.py` | (vi) 연속성 제어 C⁰ B-spline |
| `bases/enriched.py` | (vii) 계면강화 / 분할영역 |
| `bases/fem.py` | (viii) Hermite C¹ 보요소 + x_c 회전DOF 이중화 |
| `bases/radial_fem.py` | P2용 반경 Hermite C¹ 요소(계수가 r 의존이라 요소별 Gauss 구적) |
| `reference/transfer_matrix.py` | (ix) 전달행렬 정확기준(fp64 스캔 + mpmath 정밀화) |
| `reference/bessel_annulus.py` | P2 정확 Bessel 기준(4×4 행렬식, 열 스케일 + mpmath 점화식) |
| `problems/p1_beam.py` | P1 각기둥 보 — 해석기준 모드 1–14, (K,M) 조립 |
| `problems/p2_annulus.py` | P2 환형 Kirchhoff 판 — 절점직경 m별 1D 반경 문제 |
| `problems/p3_spring.py` | P3 영폭 회전스프링 broken-H² 단일약형식 (k̂ ∈ {1,10,100,1000}) |
| `problems/p4_lshape.py` | P4 L형 평면탄성 — 3블록 등급메시 Q2 + Richardson |
| `degeneracy.py` | 축퇴 고유공간 (r,θ) 구성 + 부분공간 지표 배선 |
| `conditioning.py` | κ 4종 정규화·backward error·Cholesky·fp64 vs mpmath |
| `metrics.py` | e_λ·MAC·r_h·직교행렬·주각·**사전등록 모드분류**·Wilson |
| `cost.py` | t(ε) 라인아이템·E[T_success] |
| `drivers/` | 문제별 재생성 드라이버 + manifest |

## 사전등록값 (실행 전 동결)

`metrics.MAC_MIN = 0.9`, `metrics.ELAM_MAX = 0.05`. 모드분류 4분기
(correct / lower_mode_basin / spurious / non_converged)의 정의이므로 **데이터를 본 뒤
바꾸지 않는다**. 상수 자체가 테스트로 고정돼 있어 변경하면 실패한다.

## 진행 상태

- **계획 1 완료** — 결정론적 기반 + P1 + P3 (master 머지 `7999a47`)
- **계획 2 완료** — P2 정확 Bessel 기준 + 반경 FEM + 축퇴 지표, P4 등급메시 Q2 + Richardson
- 계획 3: 신경망 arm 7종 × 초기화 사다리 I0–I5 × 50시드 (torch, `gb10-pinn:26.04` 컨테이너)
- 계획 4: 표·그림 렌더 + 논문 md 정본화(`docs/paper2-cs/`) + docx

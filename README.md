# mpnv-lab — Newsvendor đa sản phẩm với ngân sách chi phí cố định: conic, perspective và Lagrangian cuts

Mô phỏng chính xác bài báo **Chernonog & Goldberg, "Conic
Reformulations and Lagrangian Decomposition for the Multiproduct
Newsvendor Problem with a Fixed-Cost Budget Constraint"**
(arXiv:2612.28446, nộp 17/12/2026; đã đọc abstract + toàn văn HTML
Mục 1–6, Proposition 1–6, công thức (1)–(17), Remark 1, Figure 1).

Bài toán (2): chọn tập sản phẩm `z ∈ {0,1}^n` và lượng đặt `x ≥ 0`
tối đa hoá `Σ π_i(x_i)` với dung lượng chung `Σ x_i ≤ C`, ngân sách
chi phí cố định `Σ k_i z_i ≤ K`, `x_i ≤ M_i z_i`. Ở quy mô nhỏ mọi
đại lượng bài báo phải dùng solver MIP/conic đều tính được chính xác
tuyệt đối tại đây:

- **Oracle**: liệt kê mọi tập sản phẩm khả thi (2^n, n ≤ 16), mỗi tập
  đánh giá `φ(z)` bằng water-filling chính xác trên giá dung lượng
  `ν` (kể cả đoạn phẳng "bảo đảm" `[0,a_i]` và atom rời rạc).
- **Nới lỏng liên tục** của ba công thức — big-M ngây thơ (2), big-M
  tách đoạn (8)/(13)/(15), perspective (10)/(16) — giải qua đối ngẫu
  Lagrangian hai nhân tử `(ν, μ)`, tối ưu từng sản phẩm dạng đóng.
- **Lagrangian cuts** (5)–(6): master giải bằng liệt kê tập, cắt tách
  tại `z` nguyên bằng `ν_z` tối ưu của Proposition 4.
- **Rút gọn NP-hard** Proposition 2 (knapsack nhị phân, số hữu tỉ
  chính xác `Fraction`) và Proposition 3 (knapsack liên tục có lực
  lượng, cầu suy biến).
- **Distribution-free**: cận shortage Scarf/Gallego–Moon
  (Proposition 5), cận phương sai `Var(min{D,x}) ≤ (σ/μ)²x²`
  (Proposition 6), mô hình phạt phương sai (15)–(16), `λ_max`.
- Instance theo đúng sơ đồ sinh Mục 6.1 của bài báo (`a~U[0,100]`,
  `b-a~U[100,500]`, `c~U[0,10]`, `p=c(1.1+U[0,1.4])`,
  `s~U[-0.9,0.9]c`, `C=r_3 Σx^U`, `k_i=π_i(x^U)+ε`,
  `K=κ/101 Σk`). Thư viện chuẩn thuần, 26 test, benchmark 15 bảng
  (~105 giây).

## Phát hiện chính (benchmark 15 bảng)

- **Perspective uniform gần như đóng kín bài toán; triangular/df thì
  không.** Gap nới lỏng trung bình tại n=12, κ=50: uniform
  naive/bigm/persp = 23,7/16,9/**2,5%** (max 5,9); triangular
  21,7/16,6/**11,8%**; df (n=10) 18,3/18,3/**14,6%**. Đúng cơ chế
  Remark 1: perspective triangular chỉ chạm đoạn `[a_i,m_i]`. Trên
  sản phẩm Figure 1 (`[50,350]`, p=10, c=4, s=1): perspective uniform
  trùng **đúng bao lồi** `z·π(x^U)` (excess 0,0; big-M tách đoạn
  excess tối đa 150,0 = 25% thang, naive 215,6 = 36%); triangular
  perspective vẫn excess 61,4 (8,8% thang) so big-M 91,4 (13,2%).
- **Nới lỏng big-M ngây thơ làm ngân sách cố định biến mất hoàn
  toàn.** Bound naive bằng đúng `φ(toàn bộ sản phẩm)` trên cả 5 seed
  kiểm tra, không đổi khi `M` tăng từ `x^U` lên `4x^U`: lượng `z`
  phân số cần thiết `Σ k_i x_i/x^U_i` chỉ bằng 0,72–0,99 lần `K` nên
  ràng buộc (2d) không bao giờ chặt trong nới lỏng. Đây là lý do định
  lượng vì sao phải tách đoạn/perspective chứ không chỉ thu nhỏ `M`
  theo Proposition 1.
- **Lagrangian cuts hội tụ cực nhanh ở quy mô này**: 2,5–3,5 vòng
  trung bình cho n=8..16 (max 4), trong khi master liệt kê 2^n tập —
  khớp hướng bài báo (cuts thắng solver conic), nhưng lưu ý master ở
  đây được giải chính xác bằng liệt kê, không phải B&B.
- **κ và dung lượng**: gap perspective uniform không đơn điệu theo κ
  (0,69/0,31/**2,49**/0,64/0,0% tại κ=10/25/50/75/90) — đỉnh đúng
  κ=50 mà bài báo chọn vì "khó nhất"; gap big-M sụp 66,7→0,0% khi κ
  tăng. Theo `cap_frac`: gap persp đỉnh 3,3% tại 0,2, về ~0 khi dung
  lượng lỏng (ν→0, fill < 1).
- **Tính chất marginal sụp đổ khi có ngân sách cố định** (điểm xuất
  phát của bài báo): không có (2d), 0/20 instance vi phạm "marginal
  sản phẩm chưa đặt ≤ marginal nhỏ nhất của sản phẩm đã đặt bị chặn
  dung lượng"; với κ=50, **14/20** vi phạm, excess trung bình 6,76.
- **Heuristic xếp hạng**: greedy theo lợi nhuận/dung lượng
  (`π(x^U)/x^U`) đạt 99,6% optimum (min 98,3), thắng greedy theo
  `π/k` (96,9%, min 86,4 — đúng khóa tương quan `k_i=π_i(x^U)` làm
  tỉ số này gần hằng), margin `p-c` 99,1%; local search add/drop/swap
  từ khởi đầu tốt nhất 99,6% nhưng từ `per_k` kẹt 98,5% (min 92,1) —
  cực trị địa phương 1-swap là thật.
- **Proposition 2/3 tái lập tuyệt đối**: `π_i(x*)=r_i·G` đúng dạng
  hữu tỉ (`G=1/8, 9/32, 81/200` tại γ=1/2, 3/4, 9/10), optimum bằng
  `G`×knapsack DP 24/24 instance; rút gọn lực lượng khớp knapsack
  liên tục tới 1e-13.
- **Cận distribution-free sắc nhưng lỏng trên luật thật**: tỉ số
  shortage/cận Proposition 5 đạt 0,994–1,000 trên họ hai điểm (sắc),
  nhưng chỉ 0,87 tại `x=μ` và 0,19–0,37 tại `x=1,5μ` cho uniform cùng
  mô-men — mô hình df trả giá bảo thủ tăng theo `x/μ`. Proposition 6:
  tỉ số đúng `(1-q)²` trên ví dụ sắc của bài báo (q=0,001 → 0,998),
  nhưng trên lưới hai điểm μ=200, σ=80 tỉ số tối đa chỉ 0,74.
- **Phạt phương sai đổi tập chọn trước khi đổi lượng đặt**: λ tăng
  0→1e-3, `Σx` giữ nguyên bằng `C` trong khi tập chọn nhảy 3→7 sản
  phẩm và lợi nhuận thật (luật hai điểm cùng mô-men) không đơn điệu
  (3207 → 3636 tại λ=1e-4 → 3385 → 722 tại λ=1e-2 > λ_max=0,0069).
- **Ngoài mẫu** (cầu thật hai điểm, fit từ mẫu): empirical thắng áp
  đảo (92,0→99,0% optimum thật khi T=10→300), df+phạt phương sai
  76,0→87,8, df thuần 65,9→59,4 (tệ dần khi mẫu lớn vì cận Scarf
  không hội tụ về luật thật), uniform/triangular kẹt ~55% — ở đây
  cầu thật hai điểm là trường hợp xấu nhất cho mô hình tham số, ngược
  dữ liệu bán lẻ thật của bài báo; ghi rõ để không suy rộng.
- **Xấp xỉ normal (Mục 5.3) tái lập**: KS uniform 0,0572, triangular
  0,0164, tỉ số 3,48 đúng bài báo; tổn thất lợi nhuận tại x^U xấp xỉ
  chỉ 0,21% (uniform) và 0,018% (triangular).

## Đơn giản hoá ghi rõ

- n ≤ 16 (oracle liệt kê) thay n=100–700 + Gurobi của bài báo; master
  cuts giải bằng liệt kê thay B&B/lazy callback, nên số vòng cắt là
  cận dưới lạc quan cho số node.
- Nới lỏng giải qua đối ngẫu Lagrangian (Nelder–Mead + tối ưu từng
  sản phẩm dạng đóng/Newton), chính xác tới ~1e-4 tương đối, không
  phải SOCP solver.
- Lợi nhuận df dịch hằng số `θ_i(0)-(p_i-s_i)μ_i` để `π_i(0)=0`
  (đúng offset bài báo dùng ở Mục 6.1); cận Scarf gốc kiểm tra riêng
  ở dạng chưa dịch.
- Ngoài mẫu dùng cầu thật hai điểm tổng hợp, không phải dữ liệu bán
  lẻ thật; kết luận ngược bài báo ở điểm này là hệ quả của luật thật
  đã chọn.

## Chạy

```bash
python3 -m unittest discover -s tests          # 26 test, ~3 giây
PYTHONPATH=. python3 benchmarks/bench_mpnv.py  # 15 bảng, ~105 giây
```

## Hướng v0.2

B&B thật cho master cuts (node count so perspective tại n=30–60,
κ quanh 50); perspective triangular mở rộng cả đoạn `[m_i,b_i]` bằng
biến `y_i` (kiểm tra excess 61,4 còn lại có đóng được không);
perspective df cho cả hạng tử căn Scarf; cầu thật lognormal/Poisson
ngoài mẫu để đối chiếu kết luận dữ liệu bán lẻ; heuristic
Lagrangian-dual + local search 2-swap phá cực trị 92,1%.

---

**English summary.** Exact small-scale simulation of Chernonog &
Goldberg's multiproduct newsvendor with a fixed-cost budget
(arXiv:2612.28446): subset-enumeration oracle with exact water-filling
φ(z), continuous relaxations of the naive big-M / split big-M /
perspective formulations via their Lagrangian duals, Lagrangian cuts,
both NP-hardness reductions in exact rationals, and the
distribution-free Scarf/variance bounds. Findings: perspective closes
the uniform gap to 2.5% but only to 11.8% (triangular) / 14.6% (df),
exactly the Remark 1 mechanism; the naive big-M relaxation makes the
fixed-cost budget vanish entirely (bound = φ(all products), invariant
in M); Lagrangian cuts converge in ≤4 rounds at n≤16; the marginal
property fails in 14/20 instances once the budget binds; Scarf's bound
is tight on two-point laws but increasingly conservative for uniform
demand above the mean. Pure standard library, 26 tests, 15-table
benchmark.

# What does a projection head guarantee?

A head can remove timing differences from two descriptions of the same trend. The encoder might still encode timing, or it might already have lost it. Test those possibilities at the layer that will actually be used. The [practical guide](projectors.md) gives starting configurations. This chapter distinguishes mathematical guarantees over the reals from numerical checks, measured outcomes and open questions.

## 1. Does agreement survive removing the heads?

**Contract.** Evaluate both encoders on the same indexed states, in the same order and with unit weights. Use a fixed representation per state, for example the mean of each layer’s activations over the same specified views (average after applying the head for $Z$). Center the rows across states separately for each layer. In particular, first apply a nonlinear head to the original features, then center its outputs. Let $H_i,Z_i$ denote those centered matrices. The comparison needs correspondence at evaluation. No pairing is required for the algebra during training. Two independent training losses do not imply agreement at the outputs.

Define $K(X)=XX^\top$, $R_i=K(H_i)-K(Z_i)$, and $\Delta K_H=K(H_A)-K(H_B)$, similarly for $Z$. All matrix errors below use the Frobenius norm. Compare raw scales or report any scaling explicitly. Centering removes offsets, while multiplying features by two multiplies their Gram by four.

**Proved.** The identity $\Delta K_H=\Delta K_Z+R_A-R_B$ gives a two-sided error certificate

$$
\left|\|\Delta K_H\|_F-\|R_A-R_B\|_F\right| \le \|\Delta K_Z\|_F.
$$

If output Grams match, transfer holds **if and only if** the two signed distortions coincide. With small output error, a much larger distortion difference forces poor transfer. **Consequences.** Along any sequence with vanishing output error, encoder error tends to zero exactly when the distortion difference does. Equal large distortions can cancel. The upper bound is attained when the two summands point in the same direction, for example by applying a common scalar contraction to both inputs.

Gram equality means a linear isometry between the spans of the centered rows carrying corresponding rows to each other. This works with unequal widths or redundant rows. The proof sends each linear combination to its counterpart and uses equality of squared norms to ensure independence of the coefficients chosen. It determines no map off those spans. An ambient isometric equivalence requires equal widths. For approximate agreement, every squared pairwise distance changes by at most $2\|\Delta K_H\|_F$ by Cauchy–Schwarz on four entries. Two opposite points rescaled by two attain equality. This bound needs no inverse. Reconstructing coordinates in a poorly conditioned basis is a different question.

**Partial isometries.** With row convention $Z=HW$ and $P=WW^\top=P^2$, the signed distortion equals $K(H(I-P))$. Indeed $P(I-P)=0$, so retained and discarded components are orthogonal. For a general head, $R$ can have negative eigenvalues and need not be the Gram of any discarded features.

**Failure examples and numerical extensions.** Take two scalar states encoded as $-1$ and $1$ by one encoder, $-2$ and $2$ by the other. Identity and division by two give identical, nonconstant outputs with invertible heads. Squaring both instead gives constant outputs that coincide after centering. Appending the same nonconstant coordinate to both inputs and passing it through unchanged also makes this nonlinear failure possible without a collapsed output.

**Use it.** On held-out matched rows log the three norms in the inequality alongside both feature scales. On large sets use the same sampled rows for all terms and recenter the subset. Divide each norm by the state count to compare root mean square entry errors across sample sizes. This is a diagnostic on the measured states, without a generalization bound. [Xue et al., Theorem 3.8](https://arxiv.org/pdf/2403.11391) exhibit feature retention under a specific diagonal nonlinear model. [λ-JEPA](https://arxiv.org/pdf/2609.35288) reports low backbone effective rank despite projector regularization. Neither observation licenses replacing one Gram by the other.

[Lean proof](../lean/StableSSL/Projectors/Transfer.lean) · `centered_sum`, `centered_linear`, `row_span`, `gram_iff_isometry`, `transfer`, `transfer_iff`, `residual`, `distance_error`, `centered_distance`, `failures` · [CPU checks](../tests/test_projector_transfer.py)

## 2. When is a separate training head necessary?

**Contract.** First freeze the features. For an anchor $x$, another view $y$ and a different state $z$, require

$$
\|g(x)-g(y)\|\le\varepsilon,\qquad \|g(x)-g(z)\|\ge m,\qquad m>0,\quad\varepsilon\ge0.
$$

Choose these distances from the intended information contract. They are not statistical pass criteria. For example, a timing shift may leave a trend unchanged while remaining valuable for localization. Preserving the shift at the input of the head means keeping $x,y$ distinguishable. The second inequality separately prevents collapse at the output. If a full encoder is trainable and allowed to forget timing, it may already produce features satisfying both inequalities directly. A soft loss may also tolerate disagreement.

**Which map can do this?** Identity works exactly when the original distances satisfy both constraints. If the semantic contrast is no longer than the positive difference and $m>\varepsilon$, even arbitrary uniform rescaling fails. On $(0,0),(1,0),(0,1)$, reading the second coordinate achieves zero positive distance and unit semantic distance. Swap the roles and the first coordinate works. Each task has a fixed solution. No single function can solve both simultaneously with those margins. Task information is needed to choose the map. It can come from prior knowledge or fitting. Existence gives no optimizer guarantee.

**Rule out an entire class.** Form positive differences $u_i$ from features that should agree. If a semantic difference satisfies $v=\sum_i a_i u_i$, every affine head meeting those constraints obeys

$$
m\le\|Wv\|\le\varepsilon\sum_i |a_i|.
$$

Bias cancels. A strict violation rules out even an optimized affine head. Smaller coefficient sums yield stronger certificates. Check the reconstruction residual first. For bounded $W$ and $v=\sum_i a_i u_i+r$, the triangle inequality adds at most $\|W\|_{\rm op}\|r\|$ to the right side, so a large gain can invalidate an approximate certificate.

**Sharp example.** Bring the views at $1,-1$ together while keeping the anchor $1$ separated from zero. Every affine head in every width has positive distance exactly twice the semantic distance. At $\varepsilon=2m$ scaling by $m$ works. Below that, first take $m=1$. A two-unit ReLU head $g(t)=\max(t,0)+\max(-t,0)$ achieves $(0,1)$ and is 1-Lipschitz. For arbitrary $m>0$ multiply that head by $m$. The resulting Lipschitz constant $m$ is minimal because the anchor and zero are one unit apart. Nonlinearity is necessary in this example, learning its weights is optional.

**Interpretation.** [DirectCLR, Table 1](https://arxiv.org/pdf/2110.09348) studies a fixed coordinate restriction during training. [Bordes et al., Figure 6](https://arxiv.org/pdf/2206.13378) compare layers within each run. [Ouyang et al., Theorems 3.1–3.2](https://arxiv.org/pdf/2503.00507) study information under conditional independence and information-flow assumptions. A lower bound that becomes weaker for identity cannot establish that actual performance declines. A suitably chosen scalar linear projection can separate finitely many distinct points. Whole-subspace recovery is a stronger requirement.

[Lean proof](../lean/StableSSL/Projectors/Necessity.lean) · `feasible`, `constant_fails`, `identity_iff`, `uniform_obstruction`, `task_order`, `incompatible`, `linear_margin`, `residual_margin`, `affine_obstruction`, `affine_boundary`, `fold`, `scaled_fold` · [CPU checks](../tests/test_projector_necessity.py)

## 3. How wide, and how stable?

**Choose the information contract first.** Suppose the frozen feature vector is $s+n+e$ in $d$ Euclidean coordinates. Specify linear subspaces $S$ for signal and $N$ for variability to remove. Allow every combination of $s\in S,n\in N$. The perturbation $e$ can point anywhere. For a trend task, phase may be nuisance. For localization it belongs in the signal. The following guarantee depends on this modeling choice.

**Proved.** A linear map into $D$ coordinates that kills $N$ and is injective on all of $S$ exists exactly when

$$
S\cap N=\{0\},\qquad D\ge\dim S.
$$

An intersection vector must map to zero. Conversely, remove $N$ orthogonally with $Q=I-P_N$. Its restriction to $S$ is injective under the intersection condition. Orthogonally project onto $Q(S)$ and invert that restriction. The resulting decoder $R$ has output space $S$, which can be represented in $\dim S$ orthonormal coordinates. A prescribed map can still discard a needed direction. Check the actual restricted rank. A finite lookup table is outside this guarantee.

**Sharp stability.** Ask for $Rs=s$ and $Rn=0$. For any $c>0$, a decoder with $c\|Rx\|\le\|x\|$ for every input exists exactly when

$$
\|Qs\|\ge c\|s\| \quad\text{for all }s\in S.
$$

Indeed the decoder above attains this bound. No linear head that kills $N$ and has at least unit gain on $S$ can beat it, since $WQs=Ws$. Consequently $c\|R(s+n+e)-s\|\le\|e\|$. An orthogonal projection that kills $N$ and has unit gain on the signal requires $S$ orthogonal to $N$. An oblique decoder can preserve nonorthogonal signals at a cost.

**Computing the constant (variational interpretation).** For nonzero $S$ take orthonormal column bases $U,V$ of $S,N$. The largest feasible $c$ in the inequality is the smallest singular value of $(I-VV^\top)U$. For nonzero $N$ this equals $\sin\theta_{\min}$, since the squared norm on unit coefficients $a$ equals $1-\|V^\top U a\|^2$. This is the variational definition of the smallest principal angle. If the value is zero, recovery fails. For $N=0$ the value is one. For $S=0$ use the zero decoder and no angle. In two dimensions with nuisance along the first axis and a signal at angle $\theta$, reading the second coordinate and dividing by $\sin\theta$ gives exactly the amplification $1/\sin\theta$ at positive acute angles. Widening the output cannot fix near-parallel directions.

**Use it.** Estimate bases on training data only, for example from controlled within-state differences and semantic contrasts. Report singular values and uncertainty in estimated subspaces. Validate recovered attributes on separate states. The smallest singular value from a thin SVD of a wide matrix can hide a kernel. Check the input dimension and rank explicitly.

- The intersection condition requires encoder width $d\ge\dim S+\dim N$. In a linear stack a hidden width $H$ below $\dim S$ loses recoverability even if the final $D$ is huge. Width beyond that bound can change optimization and nonlinear capacity. [Garrido et al., Table S5](https://arxiv.org/pdf/2206.02574) isolate hidden width at fixed output. [LeNEPA, Table 5](https://arxiv.org/pdf/2607.00958) reports no further improvement for larger heads in its setting and omits the full capacity grid.
- The loss sees $D$. For $B,D\ge 1$ and $V\ge 2$ views per object, centered signal rank is at most $\min(D,B-1)$ and within-object rank at most $\min(D,B(V-1))$. The [MMSE floor](losses/mmse-lw.md#what-shrinkage-cannot-fix) for the mean over $D$ coordinates with positive definite noise gives a lower bound of $1-\min(D,B-1)/D$. For nonzero signal and strictly positive noise, finite strengths leave a strict gap to this floor. Increasing the number of views $V$ cannot lift the signal rank ceiling. A narrow batch does not impose a population dimension limit.

[Lean proof](../lean/StableSSL/Projectors/Width.lean) · `reject_eq_zero`, `decoder`, `necessary_gain`, `width_iff`, `stable_iff`, `unit_gain_iff`, `minimal_coordinates`, `recovery_error` use the variational inequality directly. [CPU checks](../tests/test_projector_width.py) use SVD and a pseudoinverse to evaluate it. See also [centroid_rank and mmse_rank_floor](../lean/StableSSL/Shrinkage.lean) and [Helmert contrasts](../lean/StableSSL/Helmert.lean).

## 4. Does an invisible direction stay fixed during learning?

Use column vectors in this section. Let $P$ be the orthogonal projection onto a subspace $K$, $Q=I-P$, $\delta=x-y$, and $L=\|P\delta\|^2/2$. This isolates view agreement. A trainable zero head would already minimize this term. A full SSL objective also needs an anti-collapse mechanism.

**Free features.** The slope for velocity $v$ of the difference is $\langle P\delta,v\rangle$. Updating both features simultaneously by plain gradient descent preserves their sum and gives

$$
P\delta'=(1-2\eta)P\delta,\qquad Q\delta'=Q\delta.
$$

Every nonzero visible difference contracts exactly for $0<\eta<1$. At $\eta=1/2$ it vanishes in one update. Identity removes all differences at that step. A fixed head leaves the invisible component intact in this model. With an independent frozen target only one feature moves, giving factor $1-\eta$ and contraction for $0<\eta<2$.

**Shared weights.** Let $\delta(\theta)=A\theta+b$ with a fixed affine difference map. The gradient is $A^\top P\delta$. The feature update is now

$$
\delta'=\delta-\eta AA^\top P\delta.
$$

For nonzero step size the invisible component stays fixed for **every ambient difference** exactly when $QAA^\top P=0$. Equivalently $AA^\top$ sends $K$ into $K$. In finite Euclidean coordinates, even for **one fixed offset** it suffices to check all parameters. Write $T=QAA^\top P$. Subtract the test at zero from that at arbitrary parameters to obtain $TA=0$. Then $TT^\top=(TA)A^\top Q^\top=0$ because $P^2=P=P^\top$, so $T=0$. For a particular trajectory the operator need only vanish on the observed differences. For a batch, stack differences and Jacobians vertically and use a block-diagonal projection. The resulting test includes every cross-pair block $QA_i A_j^\top P=0$ for a sum of pair losses with one fixed offset per pair. Per-pair checks alone miss those terms. Free features correspond to $A=[I,-I]$. In contrast, for $\delta(t)=(t,t)$ and a loss on the first coordinate, both coordinates change by $-\eta t$.

**Local version.** For differentiable differences take $A$ to be the Jacobian at the current parameters. The displayed update then has an additional $o(\eta)$ term as $\eta$ tends to zero. For $\delta(t)=(t,(t-1)^2)$ at $t=1$, the hidden derivative vanishes but one step changes that coordinate by $\eta^2$. Measure $QAA^\top P\delta$ with a reverse pass followed by a Jacobian-vector product. Compare its product with $-\eta$ to $Q(\delta'-\delta)$ on the same batch. Momentum, adaptive preconditioning, weight decay and other losses can all change the result.

**Joint training.** For an end-to-end linear map $WU$ with encoder $U$, head $W$ and loss gradient $G$ with respect to the product, the simultaneous Euclidean gradients are $B=GU^\top$ and $A=W^\top G$ respectively for $W,U$. With these gradient formulas the following are exact finite-step identities

$$
W'U'=WU-\eta(GU^\top U+WW^\top G)+\eta^2 BA,
$$

$$
W'^\top W'-U'U'^\top=W^\top W-UU^\top+\eta^2(B^\top B-AA^\top).
$$

The first-order drift cancels. The second-order term can break balance even without regularization. When $W^\top W=UU^\top$, the product's right Gram equals $(U^\top U)^2$. Every right singular mode of the encoder with gain $\sigma$ then has gain $\sigma^2$ through both layers. The relative gain of any two nonzero modes is squared. This can sharpen preference for already strong modes. It does not predict whether those modes matter to the task. Holding the product fixed and factoring it through identity at hidden width equal to input width shows why the product alone is insufficient. Balance is sufficient and can be stronger than necessary when the encoder has deficient row rank.

**Scope.** [Xue et al., Theorems 3.5 and 3.8](https://arxiv.org/pdf/2403.11391) treat a particular contrastive data model and a separate nonlinear diagonal example. [λ-JEPA, Theorem 3.1](https://arxiv.org/pdf/2609.35288) studies a regularized factorization at fixed product with positive definite encoder row Gram. Its offset balance condition differs from zero balance. Log the balance matrix and singular spectra before invoking progressive feature weighting.

[Lean proof](../lean/StableSSL/Projectors/Dynamics.lean) · `pair_slope`, `free_step`, `contraction`, `visible_contracts`, `shared_slope`, `affine_step`, `preservation_iff`, `fixed_bias_iff`, `local_step`, `coupled_example`, `joint_product`, `balance`, `progressive`. The free updates use the two opposite gradients read off from the difference slope. The matrix identities take the stated factor gradients as update definitions. [CPU checks](../tests/test_projector_dynamics.py) verify them against autograd.

## 5. Depth, activation and the collapse argument

**Start with the weakest class that meets the contract.** Stacking linear layers changes the update in Section 4. The rank of their product cannot exceed the narrowest dimension. Every linear map of rank $r$ factors through any hidden space of dimension at least $r$ by embedding its image and extending an inverse. Thus extra linear depth alone supplies no new functions at adequate widths. An affine bias adds a translation. Nonlinear depth can help when the required suppression depends on the input, as in the absolute-value example in Section 2.

**Where each activation is differentiable at its preactivation**, for $g(x)=B\phi(Ax+b)$ the local Jacobian is $J=B\,\mathrm{diag}(\phi')A$. Its rank is bounded also by the count of nonzero slopes. The induced quadratic form is $v^\top J^\top Jv=\|Jv\|^2$. This positive semidefinite matrix has exactly $\mathrm{rank}(J)$ nonzero eigenvalues, the squared nonzero singular values. On a chosen subspace the local condition number is the ratio of largest to smallest gain, infinite if the minimum is zero and some direction survives. For two layers with positive lower gain bounds $s,t$ and operator norms $S,T$, the composite has gains between $st$ and $ST$ when the bounds apply to the intervening directions. Local gains do not certify global recovery.

- ReLU is locally affine away from its kinks. Inactive units mask hidden coordinates, which may lower rank, and its second derivative is zero inside each region. The kink has no classical Hessian.
- Smooth activations such as GELU and tanh allow curvature with either sign. Saturation can make numerical rank much smaller than algebraic rank. Inspect singular values and task-relevant directions at actual samples. [Joudaki et al., Theorem 4](https://arxiv.org/pdf/2305.18399) concerns initialization under a mean-field model.
- [Extrapolated] If a fixed or single linear head fails the semantic contrasts, try a hidden activation. Compare depth at fixed loss width, then vary hidden width, reporting parameter counts. Recheck the frozen encoder and the head. No general ordering of activations follows.

### What the Hessian can tell us

For a smooth loss $L$ and a twice differentiable head along a line, set $h(t)=g(x+tu)$, $v=h'(0)=Ju$, $a=h''(0)$, $r=\nabla L(h(0))$ and $H=\nabla^2 L(h(0))$. The directional second derivative is

$$
(L\circ h)''(0)=v^\top Hv+r^\top a.
$$

**Proved.** At $v=0$, a negative interaction $r^\top a<0$ suffices for negative curvature. The same sign test applies when the first quadratic term vanishes even with nonzero velocity. More generally it suffices for the negative interaction to outweigh the pullback and any error budget. If $H$ is positive semidefinite and either the head is affine on this line or $r=0$, there is no negative second variation along it.

**Limits of [Chaudhry, ICML 2026](https://proceedings.mlr.press/v306/chaudhry26a.html).** These are checks of specific inferences. They do not contest the reported experiments.

1. [Appendix B.1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chaudhry26a/chaudhry26a.pdf#page=17) constructs a whitening map for a *fixed* Hessian on its positive modes. If replacing the head changes the point where the Hessian is evaluated, keep that output fixed, for example with an affine offset, or verify the new Hessian separately. Rank alone gives no sign.
2. [Theorem 4.1 and Appendix B.6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chaudhry26a/chaudhry26a.pdf#page=20) invoke density of matrices with a negative eigenvalue. Every symmetric matrix within operator distance strictly less than one of identity is positive definite. Thus the density step fails in both the proceedings and [arXiv v1](https://arxiv.org/pdf/2605.17180v1). Moreover Definition 2.1 gives only $r\le k$ for output width $k$. A nontrivial nullspace requires $\mathrm{rank}(J^\top HJ)<d$, for which $r<d$ is sufficient but only described as typical. The open ball argument works at any rank. Even granting a full-support interaction law, every such open ball has positive probability. With a PSD pullback this event forbids negative curvature. For an asymptotic counterexample to the probability inference, mix a continuous law supported inside that ball with a full-support Gaussian on symmetric matrices, half each in every dimension. The chance of no negative curvature stays at least one half. B.6 acknowledges the interior and argues for vanishing relative volume, with Wigner matrices as motivation in Remark B.2. A probability conclusion needs a specified concentration law. This mixture refutes the implication from support alone. It need not arise from the paper’s network initialization and says nothing about a specified Wigner ensemble. The law of a contraction of random head Hessians with a residual that depends on the head also needs justification.
3. The linear-head PSD conclusion needs nonnegative output curvature on the image of the head. Smoothness alone cannot supply it. A nonzero output residual does not establish stationarity of the representation. Check $J^\top r=0$. With identity and $L(z)=(1+z)^2/2$ at zero the Hessian is positive, yet a first-order descent direction exists. At a stationary point, a PSD Hessian alone cannot rule out higher-order descent, as $-t^4$ shows. For the smooth head $h(t)=kt^2/2$ with that same squared loss, zero is stationary, the residual is one, and the composed curvature is exactly $k$. Both signs are possible. These scalar examples isolate logical steps, without modeling an entire training distribution.
4. For Corollary 4.2, apply the same chain rule once more to the encoder. A reachable negative direction lifts if the representation gradient vanishes or the extra acceleration term is small enough. Surjectivity of the encoder Jacobian alone is insufficient. For $f(t)=t+t^2$ and outer objective $z-z^2/2$ at zero, $f'=1$ and curvature changes from $-1$ to $+1$. A stationary point and a negative Hessian direction are the relevant strict-saddle test. Neither yields a finite-time escape guarantee for the optimizer.

**Diagnostic.** Hold the residual fixed to compute the interaction as the Hessian of its dot product with the head. Compare with the full directional Hessian and the pullback. For train-mode BatchNorm take the entire batch as the variable.

[Lean proof](../lean/StableSSL/Projectors/Curvature.lean) · `bottleneck`, `factor_linear`, `active_width`, `chain_gain`, `metric`, `metric_spectrum`, `hessian`, `curvature_sign`, `negative_with_slack`, `positive_ball`, `quadratic_head`. The coordinate activation formula uses the ordinary chain rule in prose. The probability mixture and interpretation of the paper are mathematical arguments above. [CPU checks](../tests/test_projector_curvature.py) exercise actual activations, second derivatives and counterexamples.

## 6. What does normalization remove?

For an unnormalized layer the normalization Jacobian is identity. All scale and shift directions reach the next layer, which can still ignore them. For each normalized **block**, let $C$ subtract the block mean or act as identity. Put $y=Cx$, $r=\sqrt{q y^\top y+\epsilon}$. For $r>0$, before the learned scale and offset, the output is $y/r$ and the Jacobian is

$$
J=\left(I/r-qyy^\top/r^3\right)C.
$$

| Operation | Block and centering | Divisor and consequence |
| --- | --- | --- |
| Training BatchNorm (BN) | One channel across $n$ observations, centered | $q=1/n$. Other objects or crops can affect this one. |
| LayerNorm (LN) | All $n$ features in one row, centered | $q=1/n$. Adding a constant across features has no effect. |
| RMSNorm | All $n$ features in one row, no centering | $q=1/n$. A constant offset can change direction. |
| L2 unit scaling | One vector, no centering | $q=1$, $\epsilon=0$ above the norm floor. |

**Proved.** In the range of $C$, tangential directions perpendicular to $y$ have gain $1/r$. A nonzero radial direction has gain $\epsilon/r^3$. Their ratio (radial over tangential) is $\epsilon/r^2$. A centered block annihilates the constant direction even for positive epsilon. At zero variance with positive epsilon the centered Jacobian is $C/\sqrt{\epsilon}$. At width one with positive epsilon LN leaves only the bias. Without epsilon a zero denominator is outside the formula's domain.

For learned elementwise scale and bias, $a=\gamma\odot(y/r)+\beta$, backpropagate $J^\top(\gamma\odot\nabla_a L)$. The scale gradient sums upstream gradients times normalized activations over shared uses. The bias gradient sums the upstream gradients. Zeroing a BN channel scale or the entire LN scale vector can block input gradients while the scales still receive updates. A single zero LN scale need not freeze that input feature. Nonuniform scales can change angles. A common bias disappears on centering across rows but may matter before an activation or unit scaling.

**Different epsilon conventions.** PyTorch's L2 normalization uses $\max(\|x\|,\delta)$ with positive floor $\delta$. Below it all gains equal $1/\delta$. Above it the radial gain is exactly zero. At equality the two radial derivatives disagree. An autodiff convention there is not a classical derivative. For empirical comparisons of normalization locations in BYOL and SimCLR see [Richemond et al., Table 1](https://arxiv.org/pdf/2010.10241#page=3).

**Train versus evaluation.** For a constant training channel, the derivative from another observation is $-\gamma/(n\sqrt{\epsilon})$. A loss on one crop can update a different crop through this path. With fixed running statistics BN is a row-local affine transform of slope $\gamma/\sqrt{v_{\rm run}+\epsilon}$. With tracking disabled evaluation still uses batch statistics. For a 2-D input PyTorch training BN requires more than one observation per channel and uses divisor $n$ in the forward variance and $n-1$ for the running variance update. Count views and synchronized devices according to the actual reduction. Correlated crops are not independent objects.

**Placement.** After final LN across $D$ features, rank after centering the output across objects is at most $D-1$, even with affine parameters and positive epsilon. Feature centering loses one dimension, row scaling and feature scaling cannot increase rank, and batch centering removes the bias. For $B$ objects and $D$ features apply also the $B-1$ ceiling. The same feature constraint need not hold after a hidden LN followed by GELU. Unit length alone imposes a curved constraint and permits full centered rank, for example on all signed coordinate vectors. Training BN standardizes each channel separately, so correlated or duplicate channels can survive. It does not whiten the full covariance.

**Use it.** [Extrapolated] Compare hidden normalization before the activation with a linear final layer first. If amplitude is valuable, test an unnormalized path. If batch composition changes, measure the same example with different neighbors and again with frozen statistics. Log pre-normalization scales, the fraction under the L2 floor, affine scales and centered ranks at each layer. For the loss-specific choice see Section 7.

[Lean proof](../lean/StableSSL/Projectors/Normalization.lean) · `removeMean_slope`, `block_slope`, `affine_slope`, `removeMean_add_const`, `blockJ_zero`, `singleton_ln`, `centered_slope`, `centered_radial`, `bn_cross_slope`, `tangent`, `radial_block`, `radial_nonzero`, `shift_killed`, `coupled_bn`, `row_local`, `final_ln_rank`. [L2 proof](../lean/StableSSL/Gradients.lean) · `normalize_slope`, `short_slope`, `radial`, `clamp_kink`. [CPU checks](../tests/test_projector_normalization.py) cover Jacobians, running statistics, floor boundaries and placement.

## 7. What does each loss ask of the projector?

### MMSE with fixed covariances

Take a **fixed** positive definite noise covariance $N=LL^\top$ with invertible $L$, a fixed positive semidefinite signal covariance $S$, and $T=N+S$ in $d$ dimensions. Use row features and a $d\times D$ matrix $P$ of full column rank, $1\le D\le d$. The compressed total is invertible exactly under this rank condition since its quadratic form at $v$ is $(Pv)^\top T(Pv)$. This is the **Ratio Trace** objective of [Wang et al.](https://mmlab.ie.cuhk.edu.hk/archive/2007/CVPR07_reduction.pdf) up to conventions and scaling. Taking the two traces separately and dividing would change the problem.

**Proved.** Order the generalized eigenvalues of $Sv_i=\gamma_i Nv_i$ from largest to smallest, including zeros. The optimum is attained.

$$
\min_P\frac{1}{D}\mathrm{tr}\left((P^\top T P)^{-1}P^\top N P\right)
=m_D=\frac{1}{D}\sum_{i=1}^D \frac{1}{1+\gamma_i}.
$$

1. Diagonalize $L^{-1}SL^{-\top}$ with orthonormal columns $U$. Set $a_i=1/(1+\gamma_i)$ and $C=L^{-\top}U\,\mathrm{diag}(\sqrt{a_i})$. These generalized eigenvectors satisfy $C^\top T C=I$ and $C^\top N C=\mathrm{diag}(a_i)$.
2. Write any contender as $P=CA$. Its cost equals $\sum_i a_i w_i/D$, where $w_i$ are the diagonal entries of $A(A^\top A)^{-1}A^\top$. This orthogonal projector and its complement have nonnegative diagonal, and its trace is $D$.
3. Subtract a threshold between the selected and remaining fractions. Each selected coefficient is now nonpositive and minimized by unit weight, each remaining one nonnegative and minimized by zero weight. The threshold contribution is fixed. Taking the selected columns of $C$ attains the bound. Lean accepts any selection satisfying the threshold inequalities, so ties and permutations are allowed. Invertible changes of the selected basis preserve the cost by [congruence](../lean/StableSSL/Covariance.lean).

**Width cost.** With the next mode available, $m_{D+1}-m_D=(a_{D+1}-m_D)/(D+1)\ge0$. Equality requires that all included fractions equal the new one. A smaller mean can simply reflect selecting fewer modes. Each added mode changes the *sum* of explained fractions by $\gamma_{D+1}/(1+\gamma_{D+1})$. A good loss value alone cannot pick the number of semantic directions. Inspect both curves, retained contrasts and the batch ceiling from Section 3. For frozen features estimate the pair on training data, regularize noise once if necessary to make it positive definite, freeze the pair, solve using triangular solves, and check the projected covariances and semantic recovery on held-out data. This solves a linear problem for that pair. It provides no convergence theorem for a trained encoder.

### Why refitting the noise breaks the guarantee

Take raw within-object covariance $W=I_2$ and $S=\mathrm{diag}(1,0)$. Compare identity with $\mathrm{diag}(2,1)$, which spans exactly the same space. Recompute the isotropic target $\mu=\mathrm{tr}(P^\top W P)/2$ and noise $(1-\alpha)P^\top W P+(\alpha+j)\mu I$ after each projection. Keep $0\le\alpha\le1$ and relative jitter $j\ge0$ fixed. The second coordinate has no signal. For the first one the new noise is $u=4(1-\alpha)+2.5(\alpha+j)$. For $\alpha+j>0$,

$$
\frac12\left(\frac{u}{u+4}+1\right)
<\frac12\left(\frac{1+j}{2+j}+1\right).
$$

At full shrinkage and zero jitter, the cost drops from $3/4$ to $9/13$. The subspace alone no longer specifies a cost. Even holding the coefficient fixed does not fix the target. The [implementation](../losses/covariance_snr.py) also estimates the coefficient from object scatters and detaches it in backward. Gradients still pass through the mean variance and relative jitter above its floor. Absolute floors and retries require separate checks. The CPU example uses two objects with means $\pm(1,0)$ and two views with opposite unit deviations on axis one for the first object and axis two for the second. With shrinkage enabled the original isotropic covariance triggers the degenerate-denominator rule. After rescaling the raw coefficient is $17/(9/2)=34/9$, clipped to one. Without either regularizer both costs are $3/4$ and the scale derivative vanishes. The example also works with shrinkage disabled and positive relative jitter.

[Lean proof](../lean/StableSSL/Projectors/RatioTrace.lean) · `admissible`, `generalized`, `leverage_bounds`, `weighted`, `best_weights`, `minimum`, `sorted_minimum`, `extra_mode`, `extra_tie`, `refit`. The last theorem proves the scalar inequality after substitution. [CPU checks](../tests/test_projector_ratio.py) cover tied modes, rectangular competitors, gradients and refitting through the public loss.

### Which gradients reach the encoder?

Use the whole batch as the argument of the head when it mixes examples. Write $J$ for its Jacobian. For two output gradients $g,h$, their upstream inner product is

$$
\langle J^\top g,J^\top h\rangle=g^\top JJ^\top h.
$$

The positive semidefinite form for comparing output gradients is $JJ^\top$. Without full row rank a nonzero output gradient in the kernel of $J^\top$ vanishes upstream. [Section 5](#5-depth-activation-and-the-collapse-argument) used $J^\top J$ to measure input perturbations. These answer different questions.

**Proved.** For a loss with an agreement term, let $g\ne0$ be that term's weighted gradient at the layer under study. Let $h$ sum all other weighted gradients there and put $r=g+h$. The first-order change of the agreement term under a plain step in direction $-r$ is negative exactly when

$$
S_{\rm inv}=\frac{g^\top r}{\|g\|^2}=1+\frac{g^\top h}{\|g\|^2}>0.
$$

With $g=(1,1)$, $h=(2,-1.5)$ and $J=\mathrm{diag}(1,3)$ the score goes from $1.25$ to $-0.15$. Even an invertible head can reverse the sign. Conversely, if $g^\top r>0$ and for some $c>0$,

$$
\|g\|\,\|JJ^\top r-cr\| < c\,g^\top r,
$$

the upstream sign stays positive by Cauchy–Schwarz. This is a robustness bound for a known upper estimate of the distortion on $r$. If both upstream gradients are available, their dot product gives the exact sign directly. Equivalently, evaluate $JJ^\top r$ by a reverse pass followed by a Jacobian-vector product and dot it with $g$. When $u=JJ^\top r$ is available and $r^\top u>0$, the tightest choice for this bound is $c=\|u\|^2/(r^\top u)$, obtained by minimizing the quadratic $\|u/c-r\|^2$ in $1/c$. The sufficient condition concerns one direction. Its failure is inconclusive.

**Diagnostic.** On the same batch and with the same sampled directions, compare the score at the head output, encoder output and a selected parameter block. Include actual loss weights. Report both gradient norms separately. A layer treated as independently adjustable need not follow that step in the network. For AdamW, directly compute the agreement gradient dotted with the actual parameter change, including regularization. At zero agreement gradient the ratio is undefined. Single-term objectives need a separately defined probe such as view discrepancy. Its alignment with the actual update is a diagnostic, not a loss decomposition.

### Loss-specific decisions

These are implications of the target geometry and suggestions for checks [Extrapolated]. Feed the raw final linear output to the public losses first. A hidden norm still affects $J$. Three types of scale behavior matter.

- **Joint scale.** For the covariance ratios, scaling all rows by the same positive factor scales both covariances by its square. This preserves the ideal ratios. In the implementation assume unchanged estimator branches, relative regularization with inactive absolute floors and no active log clamp. The total radial derivative then vanishes. Individual row derivatives need not vanish.
- **Individual scale.** For losses that start by normalizing each row, every per-row radial derivative vanishes above the norm floor, with randomness held fixed. Below the floor that conclusion fails. Gradient magnitude can still change with the norm through the factor $1/\|z\|$. A head can encode amplitude as direction before normalization. Relying on the raw norm alone cannot do that.
- **Target scale.** For rows of norm at most one, summing coordinate variances (divisor $B$) and squared coordinate means gives at most one. Exact zero mean and unit variance in each of $D>1$ coordinates are impossible. Scaling a sphere to radius $\sqrt D$ fixes this second-moment budget but still restricts support. A finite set of tested slices need not detect every mismatch.

| Objective | What to check before changing the head |
| --- | --- |
| [MMSE-LW](losses/mmse-lw.md) [Our formulation] | Keep a linear output. Inspect centroid rank and generalized eigenvalues. Under centroid expansion the magnitude per mode scales as $\gamma/(1+\gamma)^2$ up to a common factor. Strong modes saturate. |
| [Log-Det SNR](losses/logdet-snr.md) [Our formulation] | Same covariance pair. Under the same expansion the factor $\gamma/(1+\gamma)$ stays large at high signal. Monitor shrinking within-view noise, floors and retries. Both ideal objectives have zero first variation at coincident centroids with positive definite noise. |
| [CC-PR](losses/cc-pr.md) [Adapted] | Measures angular coherence and a second moment. Compare participation ratio to the batch and width limits. Different angular distributions can have the same second moment. Inspect the batch-aware floor when changing width. |
| [SIGReg](losses/sigreg.md) [Paper] | Requires access to scale for view MSE and sliced Gaussian matching. Check agreement versus regularizer gradients and clipping. Changing batch size changes the multiplier of the Gaussian statistic. |
| [VISReg](losses/visreg.md) [Paper] | Monitor column means, scales and shape gradients separately. The shape path freezes the standard deviation in backward, so even forward scale invariance of standardized columns does not imply zero radial update. |
| [Shared Gaussianization](losses/shared-gaussianization.md) [Adapted] | Normalize individual views inside the loss. Preserve the length of their mean before multiplying by an independent random radius. A short mean signals disagreement. A unit mean for every object still permits all objects to coincide. |
| [Spherical log-SWD](losses/spherical-log-swd.md) [Our formulation] | Compare sorted slices of radius-$\sqrt D$ rows with a finite Gaussian grid. Watch raw norms and variability across slices. At ties a selected sorting gradient need not be a classical derivative. |
| [Spherical log-SIGReg](losses/spherical-log-sigreg.md) [Our formulation] | Same radius, different statistic. Count views where clipping a negative estimate to zero suppresses its gradient. |
| [Angular log-MMD](losses/angular-log-mmd.md) [Our formulation] | The kernel uses the unit Gram. Check angular spread and similarity histograms. Exact radial invariance says nothing about the strength of tangential gradients. |
| [InfoNCE](losses/infonce.md) [Paper] for two views, [Adapted] for multiple positives | Inspect positive probability mass and its imbalance across positives. A wider head cannot correct a sampling rule that treats semantic neighbors as negatives. |

[Lean proof](../lean/StableSSL/Projectors/Losses.lean) · `pulled_dot`, `agreement_sign`, `stable_sign`, `stable_agreement`, `sign_flip`, `unit_budget`, `unit_variance_impossible`. [CPU checks](../tests/test_projector_losses.py) use all ten public losses with both training BN and LN. They use the loss gradient from autograd, independently compute the head pullback and test radial behavior at fixed random draws. The [individual loss tests](../tests/test_losses.py) separately cover VISReg’s frozen denominator and a below-floor spherical example. They do not compare trained quality.

**Related proofs.** See [centroid_slopes, coincident_slopes and high_snr](../lean/StableSSL/Shrinkage.lean), [radial, m2_slope, split_slopes and plugin_second_deriv](../lean/StableSSL/Gradients.lean), [exact_batch_pr](../lean/StableSSL/Spherical.lean), [shape_pullback](../lean/StableSSL/VISReg.lean), [agreement and gaussian_iff](../lean/StableSSL/Shared.lean), [sorted_optimal](../lean/StableSSL/SWD.lean), [clipping](../lean/StableSSL/Estimators.lean), [force_sq](../lean/StableSSL/AngularBalance.lean) and [excess_split](../lean/StableSSL/InfoNCE.lean). The linked loss pages give the contracts of the individual objectives.

### Interpreting two measured normalization gaps

[Tested] The [text normalization comparison](../benchmarks/experiments/text-paramfree-sweep/summary.md) measures technical-to-Mantis recall at ten. In the single warm-start seed, switching from BN to LN moved the original-grid score from 73.83% to 73.24% for MMSE-LW and from 61.33% to 37.89% for half-range SIGReg.

[Tested] In that [same sweep](../benchmarks/experiments/text-paramfree-sweep/summary.md), SIGReg encoder effective rank rose from 237.5 to 360.1 while projector rank fell from 95.7 to 30.6. Shared Gaussianization reached 54.00% with BN and 43.36% with LN. A larger encoder rank alone does not predict retrieval.

**Candidate mechanisms [Extrapolated].** Changing normalization changes the directions suppressed by the Jacobian and whether other examples affect each gradient. SIGReg combines a scale target with an agreement term, so their alignment can change across the head. The [text sweep](losses/sigreg.md) records clipping. It does not identify the mechanism. Joint scale invariance removes one source of pressure for covariance ratios. It does not imply BN/LN equivalence. The one-seed Shared Gaussianization result is evidence against a universal explanation based solely on direct radial gradients. The replay does not report training-time floor activity. That warm-text comparison also mixes two global anchors for SIGReg with uniform pooling over eight views for MMSE-LW. No single mechanism is identified by these runs.

**Open questions.** Do these effects persist with matched anchors, optimizers, compute and batch composition? Can subspaces estimated from training augmentations predict held-out semantic retention? Does local curvature predict escape in finite stochastic training? Which anti-collapse objectives induce matching output geometry on unseen corresponding states? The present guarantees answer none of these population or optimization questions.

## 8. Closed-loop constructor laws and OOD boundaries

The factorial text sweeps (`#51`–`#54`), the 3-arm SIGReg causal follow-up (`#52`), and the 3-regime generalization checks (`#55`) isolated three concrete mathematical constraints that inform [`losses.design_projector`](../losses/projector_design.py) — along with explicit empirical regime boundaries:

1. **SNR-independent MMSE centroid-expansion slope ceiling.** Combining [`centroid_slopes`](../lean/StableSSL/Shrinkage.lean) with the AM–GM inequality $2\gamma/(1+\gamma)^2 \le 1/2$ for all $\gamma \ge 0$ proves that for any fixed positive-definite noise covariance $N=LL^\top$ and $B+1$ object centroids $M$,
   $$\left|\left.\frac{d}{da}\mathrm{mmse}(N, N + a^2 S_B)\right|_{a=1}\right| \le \frac{\mathrm{rank}(S_B)}{2D} \le \frac{\min(D, B)}{2D}.$$
   This upper bound is sharp when all active whitened eigenvalues equal $1$ and bounds the centroid-expansion derivative independently of SNR as $D$ grows past $B$ (for fixed $N$; it does not claim total gradient attenuation or exact zero gradients at positive jitter — see [`Woodbury.lean`](../lean/StableSSL/Woodbury.lean) for the unshrunk $BV-1 \le D$ limit).
2. **Norm-budget obstruction and constant-slice lower bound for Gaussianizers.** For any semi-orthogonal projection $W \in \mathbb{R}^{d \times D}$ ($W^\top W = I_D$) and encoder rows $H$ with mean squared norm $\frac{1}{B}\sum_i \|H_i\|_2^2 \le R^2$,
   $$\frac{1}{D}\sum_{j=1}^D \mathrm{Var}((HW)_j) + \frac{1}{D}\sum_{j=1}^D \mathrm{mean}((HW)_j)^2 \le \frac{R^2}{D},$$
   with population-divisor (`1/B`) variance. Because expected variance along a uniformly random unit slice $u \sim \mathrm{Unif}(S^{D-1})$ equals the coordinate-average variance $\mathrm{tr}(\mathrm{Cov}(HW))/D$, whenever $R^2 < D$ the average slice variance falls below $1$ by at least $1 - R^2/D$. Independently, any constant slice $x_i \equiv c \in \mathbb{R}$ pays at least $B(1 - \phi(t))^2 \phi(t) > 0$ at every $t \ne 0$ in `SIGReg.plugin`, though a single degenerate direction has probability zero under continuous random slicing.
   - **Empirical scope caveat (`#52` follow-up, 2 seeds):** Adding a single learned global scalar to `D=768` recovers `+5.13 pp` (`valNov`) and `+4.00 / +8.69 pp` (`MantisV2` Ridge) over unscaled `D=768` despite preserving the architectural LayerNorm rank constraint, whereas projecting out the initial `1/\gamma` LayerNorm null direction at `D=767` gave no consistent recovery (`-0.39 pp`, seeds `+3.6 / -4.4`). However, `R^2/D` alone does not predict the full ordering across `D`: `D=512` (`69.78%`, `rms=0.781`) scored lower than both `D=768` (`77.00%`) and `D=768+scalar` (`82.13%`, `rms=0.787`), and `D=768+scalar` still trailed `D=256` on `MantisV2` `TS→text` (`-5.81 pp`) with elevated gradient clipping (`0.374`). Thus scale coupling is a confirmed major contributor, while optimization dynamics and the `D=512` minimum remain open.
3. **Euclidean similarity symmetry of shrunk MMSE-LW vs. LayerNorm fixed points.** While non-orthogonal channel rescaling breaks Ledoit–Wolf shrinkage ([`RatioTrace.refit`](../lean/StableSSL/Projectors/RatioTrace.lean)), `lw_shift_invariant`, `lw_alpha_orth_scale_invariant`, and `lw_orth_scale_invariant` prove that the shrunk + relative-jittered `MMSE-LW` and `LogDetSNR` pipeline (including the recomputed shrinkage coefficient $\alpha_{\mathrm{LW}}$ above absolute numerical floors `chol_floor_abs`, `delta_tol`, and Cholesky retries) is invariant to Euclidean similarities $z \mapsto aQz + b$ ($a \ne 0$, $Q^\top Q = I_D$, $b \in \mathbb{R}^D$). By contrast, `ln_nonconstant_fixed_point_vs_bn` constructs an explicit non-collapsed $3 \times 4$ fixed point of idealized zero-epsilon row-wise `LayerNorm` where every column is non-constant (`Var = 8/9 > 0`) with nonzero mean `±1/3`: `BatchNorm` (`VISReg.standardize`) restores exact mean `0` and variance `1` on every column while `LayerNorm` leaves `X` unchanged. This establishes insufficiency of output row-wise `LayerNorm` for zero-mean/unit-variance targets; it does not by itself model hidden-layer MLP dynamics (where learned affine parameters, `eps`, and gradient clipping also enter).
4. **Generalization boundaries and Vision follow-up deconfounding (`#55`, `#60`, `#61`, 2 untouched seeds `81, 82`):**
   - **Head-family-dependent width sensitivity under `SIGReg` (`#55`, `#60`):** Across `BGE-large` (`+2.44 pp`), from-scratch `384d` BERT (`+21.34 pp`), and `ViT-S/8` `ImageNette` (`82.22%` vs collapsed `30.24%`), `BN+MLP` with `D_out ≤ d/2` avoided full-width collapse, and `SIGReg` `H` beat `Z` on `MantisV2` Ridge (`+4.59 pp` `BGE`, `+4.93 pp` `scr384`). The 2×2 `ViT-S/8` follow-up (`#60`, against matched 0-epoch `random_init` `48.90%` linear / `32.46%` k-NN) deconfounded head family (`BN+MLP` vs frozen `rand_orth`) from output width (`D=192` vs `384`): halving frozen `rand_orth` `384 → 192` rescued `+25.53 pp [+24.11, +26.97]` (`30.24% → 55.77%`, `clip 68.4% → 6.9%`, `Z_var=0.875`), consistent with norm-budget pressure and adding a 192-D linear nullspace (mechanism not isolated; `E[||h||^2]`/`Z_var` were not logged for archived `base_d384`), whereas trainable `BN+MLP` reached `~82%` at either width (`82.22%` at `D=192` vs `82.42%` at `D=384`, `Δ = −0.20 pp [−0.96, +0.52]`, `DiD = −25.73 pp [−27.34, −24.15]`, `Z_var=1.023`, `clip=1.28%`). Both changes avoid collapse non-additively; on `BGE-large` text, isolated frozen `orth256` vs `d1024` was near-null (`+0.54 pp` val novel), showing the frozen-head cliff is not universal across regimes.
   - **`BN` vs. `LN` regime dependence:** `SIGReg+LN` raised gradient clipping `11–14×` in both text regimes (`3→42%` `BGE`, `4.8→54.1%` `scr384`), producing a `+38.13 pp` `DiD` on from-scratch `scr384`, but `BGE-large` contrastive pretraining shielded accuracy (`+1.37 pp` val novel, `−2.56 pp` fresh foils, `−1.42 pp` `M_TS2T`) and outperformed the `rand_orth` no-BN fallback.
   - **PRH & Vision depth-vs-width trade-offs (`#55`, `#61`):** `wide_linear` protected unwhitened `H` Procrustes (`+5.66 pp` `BGE`, `+10.16 pp` `scr384`) and beat `MLP head_Z` on from-scratch Procrustes (`70.90%` vs `68.21%`), while trailing MLPs on `text→TS` Ridge (`−1.03 pp` `BGE`, `−2.83 pp` `scr384`). On `BGE-large` L24, untrained `initial` had higher intrinsic `uCKA/mNN10` (`0.359/0.161`) than every trained arm (`≤0.315/0.140`), and on `scr384` collapsed `sigreg-base_ln` had higher L4/L8 intrinsic `uCKA` than healthy arms — reinforcing that intrinsic similarity alone does not measure downstream utility. On `ViT-S/8` `MMSE-LW` (`#61`, `B=256`, 4 global crops, 100 ep), widening hidden dim `768 → 2048` at `n_hidden=1` did not close the `H_lin` gap (`82.65%` vs `82.71%`, `−0.06 pp [−0.80, +0.69]`, though `H_knn` rose `+0.50 pp` and `Z_lin` `+0.27 pp`), whereas adding a second hidden layer at `H=2048, D=192, BN+GELU` (`n_hidden=1 → 2`, same-cohort matched-init, adding `~4.2M` head params) yielded **`+1.15 pp [+0.41, +1.90]`** on `H_lin` (`82.65% → 83.80%`; `+1.15 pp` on both seeds), closing `~80%` (`1.08 / 1.35 pp`) of the gap to `base_ref_mlp2_bn256` (`84.06%`, residual `+0.27 pp [−0.48, +1.01]`, comparable on `Z_lin` `84.47%` vs `83.92%` and `H_knn` `84.22%` vs `83.91%`). Caveats: `(H=768, d=2)` was not run, and at `d=1` `head_Z` linear probe (`84.00%`) beat `encoder_H` (`82.65%`) on both seeds (`d2 − d1` on `Z_lin` was `+0.47 pp [−0.15, +1.10]`). See the [projector-constructor archive](../benchmarks/experiments/projector-constructor/summary.md).

[Lean proof](../lean/StableSSL/Projectors/ConstructorLaws.lean) · 15 declarations (`snr_weight_le_half`, `mmse_centroid_slope_bound`, `mmse_batch_slope_bound`, `semi_orth_row_norm_le`, `norm_budget_average_variance`, `norm_budget_deficit`, `sigreg_constant_slice_lower_bound`, `sigreg_constant_slice_pos`, `constant_slice_of_range`, `lw_shift_invariant`, `orth_frobSq_trace`, `lw_alpha_orth_scale_invariant`, `lw_orth_scale_invariant`, `ln_fixed_point_fails_gaussian_targets`, `ln_nonconstant_fixed_point_vs_bn`) · [CPU checks](../tests/test_projector_design.py)

## 9. Unified projector–loss operators (`NestedMMSE.lean` & P0/P1a/P1b boundaries)

Treating the projector $F$, covariance operator $T$, and loss readout $D$ as one coupled system $U = (F, T, D)$ yields two exact structural theorems over the reals alongside clear empirical boundaries (`#68`–`#75`; note `#68` and `#69` returned `inconclusive` due to `bert768_initial` MLM pretraining / low-power 8-block Fresh Foils and cross-loss / collinear Gram distortion):

1. **Single-Cholesky nested prefixes & block-orthogonal symmetry breaking.** For any SPD matrix $T = L L^\top$ with lower-triangular Cholesky factor $L$, every leading $d_k \times d_k$ principal submatrix satisfies $T_{1:d_k, 1:d_k} = L_{1:d_k, 1:d_k} L_{1:d_k, 1:d_k}^\top$, so solving $L_{1:d_k, 1:d_k} Y_k = C_{:, 1:d_k}^\top$ computes all prefix Pillai-trace objectives from **one** Cholesky factorization (`+0.70%` step-time overhead in `NestedMMSELWLoss`). With per-block isotropic cluster shrinkage, the nested loss is strictly invariant to block-diagonal orthogonal transformations and independent per-block scalings on nondegenerate blocks above numerical floors, while breaking cross-block orthogonal rotations.
   - **Empirical boundary (`#71`, `#72`, 100 ep `ViT-S/8` `ImageNette`, 2 seeds; historical standardized-probe protocol):** Native coordinate prefixes (`head_Z[:32]` `83.40%` lin vs. raw `B0[:32]` `56.65%`) matched post-hoc `B4_pca_Z` on linear probe (`83.49%`) while trailing on k-NN (`82.88%` vs. `83.72%`) and full `H` (`−0.88 pp`). Pairing with `BlockTriangularMLP` genuinely transferred prefix ordering into raw `encoder_H[:64]` (`+2.47 pp` over random 64-coord subsets, vs. `+0.17 pp` for dense MLP), yet still trailed post-hoc `B4_pca_H` (`84.73%` vs. `85.20%` lin, `83.08%` vs. `85.06%` k-NN) and full `H` (`−1.35 pp`).
2. **Conditional residual-isometric Gram bound.** For a shielded residual-isometric head $Z = H P + \Delta$ with $P^\top P = I_D$ and $\|\Delta\|_F \le \rho \|H P\|_F$, the retained-subspace Gram distortion obeys
   $$\|Z Z^\top - (HP)(HP)^\top\|_F \le (2\rho + \rho^2) \|HP\|_F^2.$$
   - **Empirical boundary (`#70`, `#74`, `#75`, `BGE-large` & from-scratch `384d` BERT, 2 seeds):** Under `MMSE-LW`, train-fit Tikhonov-damped ZCA on SSL text `encoder_H` closed the `+7` to `+11 pp` unwhitened MantisV2 Procrustes gap to `head_Z` on **7/7** archived MLP checkpoints (`#70`; plain LW-ZCA under-damped on `BGE-1024`). Across `η` (exploratory on val), aggressive damping (`η = 0.1`) lowered anisotropic `catch22+FFT` Procrustes on BERT/BGE (`53.68% → 37.50%` / `55.81% → 46.53%`), whereas **mild spectral smoothing (`η = 0.7`)** improved **both** isotropic `MantisV2` (`+9.3` to `+11.8 pp`, beating `head_Z` on 7/7) and anisotropic `catch22+FFT` (`+0.4` to `+3.9 pp` on 7/7) while preserving `H` Ridge (`74.97–75.49%`), making `MMSE-LW + BN+MLP` + baked mild Tikhonov ZCA (`η ≈ 0.5–0.7`, fitted on a small subsample of encoder states) a strong cross-anchor default. When strictly unwhitened `H` is required, `ShieldedResidualIsometricHead` (`ρ = 0.5`) gained `+7.91 pp` (BGE) and `+11.08 pp` (scr384) unwhitened `H` Procrustes over `BN+MLP` (with realized `ρ = 0.538 / 0.519` satisfying the loose conditional bound `0.083 ≤ 1.367` / `0.080 ≤ 1.307`), though `wide_linear` already captured most of this gain (`+6.35 / +11.77 pp`, edging `ρ = 0.5` on scr384) and retrieval/Ridge over `wide_linear` remained inconclusive (`#74`). Orthogonalizing only `W_2` (`SemiOrthogonalOutMLP`, `#75`) failed to protect unwhitened `H` (`+0.15 pp` BGE, `−1.12 pp` scr384), ruling out unconstrained `W_2` as the primary driver of encoder anisotropy.
3. **Late-training shrinkage target & clamp (`#73`, 200 ep `ViT-S/8`, 2 seeds):** Scale-equivariant `ema_w_decay=0.95` still reached `α_LW = 1.000` at ep 200 (smoothing the shrinkage target rather than preventing `α_LW → 1`) and improved 2-seed mean intermediate layers (`L3 +0.83`, `L6 +0.72`, `L9 +0.29 pp`, uneven across seeds) and `L12` k-NN (`86.82%` vs. `86.62%`), while lowering `L12` linear accuracy (`−0.79 pp [−1.54, −0.01]`). Clamping `max_alpha_lw=0.5` lowered `L6/L9`, `L12` k-NN (`86.42%`), and `L12` linear accuracy (`−1.12 pp [−1.85, −0.37]`).

[Lean proof](../lean/StableSSL/NestedMMSE.lean) · 6 declarations (`cholesky_prefix_block`, `cholesky_prefix_solve`, `cholesky_prefix_pillai`, `nested_block_orth_invariant`, `nested_cross_block_breaks`, `residual_isometric_gram_bound`) · [CPU checks](../tests/test_unified_projector_loss.py) · Archives: [Text-P0](../benchmarks/experiments/unified-p0-spectral-audit/summary.md), [Vision-P0](../benchmarks/experiments/unified-vision-p0-spectral-audit/summary.md), [P1a](../benchmarks/experiments/unified-p1a-nested-ema/summary.md), [P1b](../benchmarks/experiments/unified-p1b-residual-iso/summary.md)

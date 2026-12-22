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

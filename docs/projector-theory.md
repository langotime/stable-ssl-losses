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

### When must the head respond differently to different inputs?

**[Our formulation]** Imagine sending the same unit gradient back through a scalar output at two points. At $(1,-1)$ we want the input gradient $(1,0)$. At $(-1,1)$ we want $(0,1)$. One affine map has a constant derivative. The two-unit MLP $g(x)=\max(x_1,0)+\max(x_2,0)$ gives exactly these responses, and even a much deeper network cannot do this through a single first hidden unit without a bypass.

**Fix the question.** Work at one parameter snapshot in finite-dimensional real Euclidean spaces. Prescribe output probes $u_i$ and desired gradients $v_i$ at the input of a head $g$ on examples $x_i$. The chain rule gives $v_i=J_g(x_i)^\top u_i$ for actual responses. A probe can be a loss gradient at that snapshot or a vector deliberately reused across inputs. For a rowwise head the loss may still couple examples. For a head mixing rows, use entire batches as inputs and probes. Section 6 handles batch-stat BatchNorm directly.

**Exact affine fit.** Stack probes and targets as columns $U,V$. Every affine head, including a stack of affine layers with frozen whitening, uses a shared backward map $T$. An unrestricted forward map can realize any $T$ by taking its transpose. Let $Q$ project orthogonally onto $\ker U$ in coefficient space. Then

$$
\exists T,\ TU=V\quad\Longleftrightarrow\quad\ker U\subseteq\ker V,
\qquad
\min_T \|V-TU\|_{\rm op}=\|VQ\|_{\rm op}.
$$

Each dependence among probes must hold among the responses. Every candidate leaves the residual $VQ$ on the kernel. Conversely $V(I-Q)$ factors through $U$ since it kills that kernel. The error is the worst Euclidean error over unit coefficient combinations. Its scale depends on the weighting of the columns. The minimum here has no width or gain constraint. For freely chosen affine factors through width $H$, an exact fit additionally requires and suffices to have $\mathrm{rank}(V)\le H$.

Independent probe columns admit **any** response with an unrestricted linear head. Repeat a probe to isolate input dependence. As a two-column consequence of the general minimum, for identical nonzero probes the kernel is spanned by $(1,-1)/\sqrt{2}$ and the minimum error is $\|v_1-v_2\|/\sqrt{2}$. If both probes are zero then $Q=I$ and the error is $\|V\|_{\rm op}$ for every map. For nearly identical probes an exact fit requires $\|v_1-v_2\|\le\|T\|_{\rm op}\|u_1-u_2\|$. Report conditioning and the numerical rank convention when computing with a pseudoinverse.

**An MLP of sharp width.** Suppose every path passes through a shared first affine layer $Ax+b$ of width $H$ and the rest is differentiable at the sampled activations. Every response lies in the image of $A^\top$ even when the later Jacobians differ. Thus $H\ge\mathrm{rank}(V)$ remains necessary. For $k\ge2$ consider the scalar MLP with identity first layer and sum readout

$$
g(x)=\sum_{j=1}^k\phi(x_j),\qquad
x_i=b\mathbf{1}+(a-b)e_i.
$$

With $\alpha=\phi'(a)$ and $\beta=\phi'(b)$, unit probes give gradients $\beta\mathbf{1}+(\alpha-\beta)e_i$. If $\alpha\ne\beta$ and $\alpha+(k-1)\beta\ne0$, the gradients are independent. Width $k$ is therefore both sufficient and minimal **for this family**. One hidden activation layer suffices, and an all-affine stack fails at any depth. ReLU at $a=1,b=-1$ gives the coordinate vectors. The Lean proof covers specified slopes and explicitly verifies ReLU away from zero. The GELU check at $a=1,b=0$ is numerical. The construction has no normalization.

**Frozen hidden network.** For a known MLP body with Jacobians $J_i$, a common final linear readout $W$ can realize prescribed full derivatives $D_i=WJ_i$ exactly if, for every choice of perturbations $p_i$,

$$
\sum_i J_i p_i=0\quad\Longrightarrow\quad \sum_i D_i p_i=0.
$$

For a scalar readout this solves the simultaneous equations $J_i^\top w=v_i$ for unit probes. A separate feasible readout for each example may fail this joint test. For vector outputs, specifying all derivatives is stronger than matching a single probe per example.

**Limits.** These statements take the targets as given. They do not identify desirable gradients from data. Replacing the head can change the output probes produced by the loss. Shared encoder parameters can cancel differences between examples. Neither gradient matching nor its failure determines final retrieval quality, the optimizer trajectory or a universal depth.

[Lean gradient and fit proofs](../lean/StableSSL/Projectors/Pullback.lean) · `through_head`, `affine`, `realize`, `fit_iff`, `min_error`, `width_iff`, `gain_bound`, `first_width`. [MLP proofs](../lean/StableSSL/Projectors/MLP.lean) · `mlp_gradient`, `independent`, `mlp_width`, `no_constant`, `relu_gradient`, `readout_iff`. [CPU checks](../tests/test_projector_pullback.py)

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

### How LN and BN constrain the gradients of an MLP

**[Our formulation]** For one centered block of size $n$, use $q=1/n$, $\epsilon>0$, $w=\gamma\odot u$ and the same $C,y,r$ as above. For any differentiable input path the slope of the output probed by $u$ is the inner product of its input velocity with

$$
v=C\left(\frac{w}{r}-\frac{y(y^\top w)}{nr^3}\right).
$$

This follows by moving the two symmetric factors of the Jacobian across the inner product in reverse order. The input gradient sums to zero over the normalized block. Hold the probe, scale and offset fixed. LN uses a scale per coordinate. BN uses one shared scale per channel across the actual normalization group.

Consider a shared first affine layer of width $H$ immediately followed by normalization, with no bypass. Put one gradient per row in $G$ at the normalization input. For forward weights $A$ of shape $H\times d$, gradients at the encoder output are the rows of $GA$. Later layers, including activations, enter through the upstream probes.

| Operation | Constraint in the backward pass | Implication |
|---|---|---|
| LN over $H$ features | Each row of $G$ sums to zero | $\mathrm{rank}(GA)\le H-1$. Responses spanning $r_0$ directions require $H\ge r_0+1$. |
| BN over $B$ rows with current statistics | Each column of $G$ and of $GA$ sums to zero | $\mathrm{rank}(GA)\le B-1$ within this batch. Increasing $H$ cannot remove this constraint. |
| BN with fixed statistics | Constant slope per channel | It can be folded into the affine layer. No batch zero-sum constraint follows. |

The BN rank bound concerns one joint backward pass in a single normalization group. The LN bound also applies to rows collected across inputs at fixed weights. Both are necessary bounds. Changing the order of normalization and activation can invalidate the argument.

**Input dependence from LN alone.** Take $x=(1,-1,1,-1)$ and $z=(1,1,-1,-1)$, probe the first output coordinate with unit scale and perturb each input in direction $x$. Both inputs have variance one. The slopes are $\epsilon/(1+\epsilon)^{3/2}$ at $x$ and $1/\sqrt{1+\epsilon}$ at $z$. No affine map can match both. A frozen whitener is affine, even when the current covariance has drifted.

**Dependence on other rows.** In a constant batch with at least two rows, the nonzero cross derivative for $\gamma\ne0$ rules out every rowwise function, including a rowwise MLP of arbitrary width, reproducing that BN channel on all batches. The Lean statement treats one channel. For a multi-feature row function, fix every other channel to zero. This gives a scalar function that would have to reproduce the same channel on every batch, contradicting the theorem. A single batch is insufficient to conclude this. Other layers can also erase the dependence. With fixed statistics the exact affine identity requires positive running variance plus epsilon.

[Lean block proofs](../lean/StableSSL/Projectors/Normalization.lean) · `norm_pullback`, `norm_pullback_sum`, `ln_gradient_rank`, `bn_gradient_rank`, `bn_not_rowwise`, `bn_fixed`. [LN example](../lean/StableSSL/Projectors/Pullback.lean) · `ln_slope`, `ln_gap`, `ln_witness`. [CPU checks](../tests/test_projector_pullback.py) include a linear layer, LN or BN, GELU and a linear readout.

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

[Tested] In the [cross-style retrieval comparison](projectors.md#put-normalization-in-the-right-place), changing hidden BN to LN on pretrained BERT-base moved Recall@10 from 39.27% to 39.36% for MMSE-LW and from 28.89% to 13.28% for historical SIGReg (interval $[0,3]$, previously selected weight 0.5). The difference of those changes was **+15.69 percentage points** from unrounded scores (paired bootstrap 95% interval +13.46 to +17.95, conditional on two training seeds). Neural training used zero time-series/text pairs. Ridge fitting used 300 pairs per draw, three draws with 782 distinct fit pairs in total. Validation used 1,024 pairs for ridge regularization, no separate calibration pairs were used in this comparison, and testing used 1,024 held-out pairs. This measures fitted retrieval. It supplies no proof of intrinsic isometry.

[Tested] In a [different public replay](../benchmarks/experiments/text-paramfree-sweep/summary.md) with one training seed, switching SIGReg from BN to LN increased encoder effective rank from 168.4 to 253.6 while projector effective rank fell from 89.5 to 31.5. In the same replay Shared Gaussianization increased encoder effective rank (87.1 to 129.9) and lost pure-text Recall@10 (77.05% to 26.66%) despite having no per-row radial gradient above the floor. The [replay code](../benchmarks/examples/cpu_analysis.py) measures effective rank from the singular values of the two uncentered feature matrices and compares texts directly across registers. Its 2,000-pair ridge fit applies only to separate cross-modal readouts. Higher encoder rank alone does not establish better semantics. Keep this replay separate from the two-seed comparison.

**Candidate mechanisms [Extrapolated].** Changing normalization changes the directions suppressed by the Jacobian and whether other examples affect each gradient. SIGReg combines a scale target with an agreement term, so their alignment can change across the head. The [observed negative gradient alignment and clipping](losses/sigreg.md#layernorm-gradient-conflict-on-text--1561-pp) are consistent with this mechanism. Joint scale invariance removes one source of pressure for covariance ratios. It does not imply BN/LN equivalence. The one-seed Shared Gaussianization result is evidence against a universal explanation based solely on direct radial gradients. The replay does not report training-time floor activity. The historical comparison also mixes two global anchors for SIGReg with uniform pooling over eight views for MMSE-LW. No single mechanism is identified by these runs.

**Open questions.** Do these effects persist with matched anchors, optimizers, compute and batch composition? Can subspaces estimated from training augmentations predict held-out semantic retention? Does local curvature predict escape in finite stochastic training? Which anti-collapse objectives induce matching output geometry on unseen corresponding states? The present guarantees answer none of these population or optimization questions.

## Desired gradients at the deployed layer

**Working hypothesis [Extrapolated].** A direction can be stable across augmentations, useful for a semantic distinction, or easy to change through the encoder weights. These properties can disagree. A stable writing style may be irrelevant for distinguishing trends. An important event may disappear under cropping. Even a correct signal can lie outside the encoder's locally reachable changes. Measure each separately, then check whether a head redirects learning toward useful changes. This hypothesis gives no universal width, depth or normalization.

### Which training gradient helps the deployed encoder?

**[Our formulation]** Fix the task and readout first. Consider the same two inputs $x=\pm1$ and predictor $\theta x$, with labels $sx$ for either sign $s=\pm1$. The mean half-squared error is $R_s(\theta)=(\theta-s)^2/2$. Starting at zero, the slope of $R_s(-t v)$ at $t=0$ is $sv$. Over $|v|\le1$ the unique optimal training gradient is $-s$. No rule seeing only these unlabeled inputs can strictly improve both tasks to first order.

**A local target.** Choose a differentiable risk $R$ on independent examples at the deployed layer. Write $g=\nabla_\theta R$ for its **parameter gradient**. On the training batch let $J$ be the Jacobian of the encoder features with respect to the same parameters, and let $v$ be the gradient of the training loss with respect to these features, including backpropagation through the head. Hold the linear map $P$ fixed across candidate gradients. With step size $\eta>0$,

$$
\Delta\theta=-\eta P J^\top v,\qquad
-g^\top\Delta\theta=\eta v^\top q,\qquad
q=JP^\top g.
$$

The middle expression is the predicted risk reduction. Moving both maps across the inner product gives the transpose on $P$, even when $P$ is asymmetric. For $\|v\|\le1$ the maximum prediction is $\eta\|q\|$. If $q\ne0$ only $v=q/\|q\|$ attains it. If $q=0$ every feasible gradient ties. This budget controls the **feature gradient**. Parameter motion may have very different scales across directions, and the head and loss may never realize the optimum.

**Reachable changes.** For a vector of measurements with parameter Jacobian $A$, the derivative of the measurements with respect to step size at zero is $Tv$, where $T=-APJ^\top$. For a desired velocity $b$, let $\Pi$ project orthogonally onto the range of $T$. The residual $r=b-\Pi b$ is orthogonal to every achievable velocity. Over unrestricted $v$, the minimum of $\|b-Tv\|$ is $\|r\|$, with exact fit precisely when $r=0$. A norm budget or a restricted family of heads can make the minimum larger.

**Actual steps.** AdamW can change its scaling with $v$. For any optimizer, use the full applied displacement $d_i=\theta_{i+1}-\theta_i$, including momentum and decay. Evaluate the same risk throughout, holding non-parameter buffers fixed. For $L_i \ge 0$ compute

$$
S=\sum_i -\nabla R(\theta_i)^\top d_i,\qquad
B=\frac12\sum_i L_i\|d_i\|^2,\qquad
\left|R(\theta_0)-R(\theta_n)-S\right|\le B.
$$

The bound requires a gradient at every point of every step segment with $\|\nabla R(\theta_i+t d_i)-\nabla R(\theta_i)\|\le L_i t\|d_i\|$ for $0\le t\le1$. Subtract the linear term along each segment. The remaining slope has magnitude at most $L_i t\|d_i\|^2$. Comparison with the two quadratics $\pm L_i t^2\|d_i\|^2/2$ gives the single-step error. Summing the errors gives $B$.

If $S<-B$, risk increased. For runs $X,Y$, the final advantage $R(Y_n)-R(X_n)$ differs from $R(Y_0)-R(X_0)+S_X-S_Y$ by at most $B_X+B_Y$. If this predicted advantage exceeds the combined bound, $X$ finishes with lower risk. A positive score alone can fail even for $R(\theta)=\theta^2/2$ on a step from $1$ to $-2$. Sparse checkpoints permit a separate calculation along the straight chords between them. They cannot recover the intervening step scores or certify smoothness. Using a recorded displacement makes this a retrospective check.

[Lean proofs](../lean/StableSSL/Projectors/Desired.lean) · `opposite_tasks`, `score`, `risk_slope`, `unit_ball`, `measurement_slope`, `attainable`, `finite_step`, `trajectory`, `deterioration`, `advantage`, `preserves_advantage`. [CPU checks](../tests/test_desired_gradients.py)


### Which gradients can MMSE-LW produce?

**[Our formulation]** Suppose two sentences are paraphrases but the batch treats them as different objects. Can a shared affine projector make [MMSE-LW](losses/mmse-lw.md) pull their centroids together? For a direct descent step on independently adjustable encoder features, the answer is **no**. No pair of object centroids gets closer. For views of the same object the change is nonpositive. Either effect can vanish.

Use rows $z_{vb}$, residuals $E_{vb}=z_{vb}-\bar z_b$ and centered centroids $C_b=\bar z_b-\bar z$. Stack these as $E,C$. For $B,V\ge 2$ and $D\ge 1$ define

$$
W=\frac{E^\top E}{B(V-1)},\quad S=\frac{C^\top C}{B},\quad
\mu=\frac{\mathrm{tr}(W)}{D},\quad
N=(1-\alpha)W+[\alpha\mu+j\max(\mu,f)+a]I.
$$

Take the cluster shrinkage estimate $\alpha$ from the current projected batch and **hold it fixed in backward**. Fix the selected Cholesky attempt with relative jitter $j>0$, floor $f>0$ and offset $a\ge 0$. Keep $\mu$ differentiable. Set $r=j$ above the floor and $r=0$ below. We exclude $\mu=f$ and changes of numerical branch. Finite differences that recompute $\alpha$ can give another slope.

For $R=(N+S)^{-1}$ the loss is $L=\mathrm{tr}(RN)/D$. Differentiating the solve gives $dL=\mathrm{tr}(G\,dW)+\mathrm{tr}(H\,dS)$ with

$$
A=\frac{RSR}{D},\qquad
G=(1-\alpha)A+(\alpha+r)\frac{\mathrm{tr}(A)}{D}I,\qquad
H=-\frac{RNR}{D}.
$$

The gradients sum to zero across the batch. Each row shares the same two matrices.

$$
\nabla_{z_{vb}}L=\frac{2E_{vb}G}{B(V-1)}+\frac{2C_b H}{BV},\qquad
G\succeq 0,\quad H\preceq 0.
$$

For $Z=XP+c$, the gradient on $X$ has the same form using residuals and centroids of $X$ and weights $PGP^\top,PHP^\top$. These inherit the signs. Subtracting two gradients within an object cancels the centroid term. Averaging gradients over views cancels the residual term. For either feature difference $x$ and corresponding gradient difference $g$, the slope of $\|x-tg\|^2/2$ at zero is $-g\cdot x$. This gives the two distance signs above.

These are necessary constraints. The projected batch determines both weights jointly. For centroid differences even a finite direct step of size $t\ge0$ preserves noncontraction because $\|x-tg\|^2-\|x\|^2=-2t g^\top x+t^2\|g\|^2\ge0$. Within one object a large step may overshoot. The input-side signs need not survive a nonlinear head, shared encoder parameter updates or an optimizer such as AdamW. The proof uses real arithmetic and leaves floating-point errors and retry selection to the implementation.

[Lean proofs](../lean/StableSSL/Projectors/MMSEGradient.lean) · `stopped_lw_slope`, `gradient_sum`, `weight_signs`, `affine_slope`, `affine_family`, `view_sign`, `centroid_sign`, `gap_slope`, `finite_gap`, `centroid_step`.

[CPU checks against PyTorch backward](../tests/test_mmse_gradient.py)

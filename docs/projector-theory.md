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

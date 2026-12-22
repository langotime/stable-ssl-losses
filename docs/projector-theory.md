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

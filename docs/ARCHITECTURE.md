# Architecture and formulation

## Notation

| Symbol | Meaning |
|---|---|
| $I$ | Input RGB image |
| $\mathcal{M}=(V,F)$ | Clothed mesh from the baseline: $N$ vertices $\mathbf{v}_i$, faces $F$ |
| $\theta,\beta$ | SMPL-X pose (axis-angle per joint) and shape coefficients |
| $J=55$ | Number of SMPL-X joints |
| $A_j(\theta)\in SE(3)$ | Transform of joint $j$ that maps rest-pose points to posed points (the `A` returned by SMPL-X LBS) |
| $W\in\mathbb{R}^{N\times J}$ | Skinning weights of the clothed mesh, rows sum to 1 |
| $\mathbf{p}_i(\theta)$ | Pose-corrective offset carried from the body to vertex $i$ |
| $s,\mathbf{t}$ | Global scale and translation of the body |

## 0. Frame alignment

Each baseline writes its mesh in its own normalised frame. We rebuild SMPL-X from the baseline's parameters and solve a similarity Procrustes against the body mesh the baseline saved (same topology, so correspondences are exact):

$$
(s^\*,R^\*,\mathbf{t}^\*) = \arg\min_{s,R,\mathbf{t}} \sum_k \| sR\,\mathbf{b}_k + \mathbf{t} - \mathbf{b}^{\text{saved}}_k\|^2 .
$$

The clothed mesh is mapped into the SMPL-X native frame with the inverse. This handles ECON's scale, translation and axis flip without special cases (`fit/refine.py: frame_from_saved_body`).

## 1. C2: fit refinement (optimisation)

$$
\begin{aligned}
E(\theta,\beta,\mathbf{t}) ={}& \lambda_{kp}\sum_k w_k c_k\,\rho\big(\|\Pi(\mathbf{J}_k)-\hat{\mathbf{x}}_k\|^2\big)
+ \lambda_{sil}\big(1-\mathrm{softIoU}(S(\theta,\beta),M)\big) \\
&+ \lambda_{in}\frac{1}{|\mathcal{O}|}\sum_{v\in\mathcal{O}}\|\mathbf{v}-\mathbf{y}_v\|^2
+ \lambda_{0}\|\theta_{\text{body}}-\theta_{\text{body},0}\|^2 + \lambda_{ang}\sum_{a}e^{2\sigma_a\theta_a} + \lambda_\beta\|\beta\|^2
\end{aligned}
$$

- $\hat{\mathbf{x}}_k, c_k$: COCO-17 keypoints and confidences from ViTPose. $w_k$: per-keypoint weights (hips down-weighted). $\Pi$: camera projection.
- $\rho(r^2)=\frac{\sigma^2 r^2}{\sigma^2+r^2}$: the Geman–McClure robust function, so a few wrong keypoints cannot pull the fit away.
- $S$: a differentiable soft silhouette (Gaussian splat of surface samples). $M$: the person mask.
- $\mathcal{O}$: body vertices outside, or within $\delta$ of, the clothed mesh ($\delta=5$\,mm default; $12$\,mm in tuned configs). $\mathbf{y}_v$: the closest cloth point moved $\delta$ inward (refreshed every 25 steps). This keeps the skeleton *inside the clothing*, which matters more for re-posing than matching the image.
- The last three terms are the SMPLify joint-limit prior on elbows and knees, staying near the initial fit, and the shape prior.
- Stage 1 optimises root orientation and translation (100 Adam steps). Stage 2 optimises everything (300 steps).
- The orthographic camera is calibrated by matching the mesh's projected bounding box to the mask, which works for any baseline normalisation.

## 2. Skinning-weight transfer

**C1 (baseline, ECON avatarizer):** $w_{i\cdot}=\sum_{k\in\mathcal{N}_5(i)}\alpha_{ik}w^{\text{body}}_{k\cdot}$, inverse-distance weights over the 5 nearest body vertices.

**C3 (robust inpainting, Abdrashitov et al. 2023):**

1. Find the closest body point for every cloth vertex, with barycentric interpolation of the body weights.
2. A vertex is *reliable* if $d_i<d_{\max}$ (5% of the bounding-box diagonal) **and** $\mathbf{n}_i\cdot\mathbf{n}^{\text{body}}_i>\cos 30^\circ$.
3. Inpaint the unreliable set $U$ from the reliable set $K$:

$$
\min_{W_U}\ \operatorname{tr}\!\big(W^\top Q\,W\big),\qquad Q = L + L M^{-1} L,\qquad\Rightarrow\quad Q_{UU}W_U=-Q_{UK}W_K .
$$

   $L$ is the PSD cotangent Laplacian and $M$ the lumped mass matrix. The $LM^{-1}L$ (bi-Laplacian) part gives smooth weights inside skirts and coats instead of copying from the wrong limb. It is one sparse factorisation with $J$ right-hand sides.
4. Clamp to $[0,1]$, renormalise, and smooth a few rings around $U$.

Connected components with no reliable vertex fall back to closest-point weights. Pose correctives are carried by the same sparse interpolation matrix: $\mathbf{p}_i(\theta)=\sum_k \Phi_{ik}\,\mathbf{p}^{\text{body}}_k(\theta)$.

## 3. Re-posing

$$
\mathbf{x}^{\text{rest}}_i = T_i(\theta_s)^{-1}\,\frac{\mathbf{v}_i-\mathbf{t}_s}{s_s}-\mathbf{p}_i(\theta_s),\qquad
\mathbf{v}'_i = s_t\,T_i(\theta_t)\big(\mathbf{x}^{\text{rest}}_i+\mathbf{p}_i(\theta_t)\big)+\mathbf{t}_t
$$

- **LBS:** $T_i=\sum_j w_{ij}A_j$.
- **DQS (C5):** $T_i=\mathrm{DQ2M}\big(\widehat{\sum_j w_{ij}\,\mathrm{sgn}_{ij}\,\hat q_j}\big)$, where $\hat q_j$ is joint $j$'s transform as a dual quaternion and the sign is aligned to the dominant joint. The result is always rigid, so there is no "candy-wrapper" collapse under twist. The test suite checks this: volume is kept within 5% under a 150° twist, while LBS loses volume.

Sanity checks in the tests: re-posing the SMPL-X body with its own weights reproduces SMPL-X's forward pass to $10^{-7}$, and our SMPL-X wrapper matches `smplx.SMPLX` exactly.

## 4. C4: post-processing

- **Penetration:** let $\phi_b$ be the signed distance to the posed target body. Vertices with $\phi_b<\epsilon$ (2 mm) are projected out: $\mathbf{x}\leftarrow\mathbf{x}+(\epsilon-\phi_b)\,\mathbf{n}_{\text{out}}$. Three rounds alternate projection with masked Laplacian smoothing, followed by up to 5 pure-projection passes. In `"relative"` mode (`configs/C4_full.yaml`), the target is $\min(\epsilon,\phi_b^{\text{src}})$, so snug areas that already sit near or slightly inside the source body fit are not inflated outward — reducing penetration and maximum depth relative to `C2` without driving existing tight-fit penetration to zero (whereas `"absolute"` mode enforces $\phi_b \ge \epsilon$ everywhere).
- **Joint smoothing:** 2 iterations of uniform Laplacian smoothing ($\lambda=0.3$) on vertices within 8 cm of the hips, knees, shoulders and elbows.

## 5. Target poses (CAPE / 4D-Dress)

The articulation (body, hands, jaw) comes from the GT SMPL-X fit of frame $t'$. The root rotation is the GT root motion applied to our source root: $R_t = R_{\text{ours},s}R_{\text{gt},s}^{\top}R_{\text{gt},t}$. Shape stays ours. Evaluation then removes the global similarity (Section 3 of EVALUATION.md).

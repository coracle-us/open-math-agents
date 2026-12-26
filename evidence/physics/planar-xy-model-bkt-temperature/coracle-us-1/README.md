# Certified Upper Bound on the BKT Temperature of the Square-Lattice XY Model

## Result

For the classical XY (plane rotator) model on $\mathbb{Z}^2$ with unit nearest-neighbour coupling, formal Hamiltonian $-\sum_{\langle xy\rangle}\sigma_x\cdot\sigma_y$, inverse temperature $\beta\ge 0$, and free-boundary-condition infinite-volume Gibbs state $\langle\cdot\rangle_\beta$, define
$$\beta_c = \sup\bigl\{\beta\ge 0 : \langle\sigma_0\cdot\sigma_x\rangle_\beta \le Ce^{-c|x|} \text{ for some } C,c>0\bigr\}, \qquad T_c = 1/\beta_c.$$
We prove the exact **planar Bessel–Ising domination inequality**: for every finite connected plane graph $G=(V,E)$, all nonnegative edge couplings $\beta_e\ge 0$, and all vertices $x,y\in V$,
$$\langle\sigma_x\cdot\sigma_y\rangle^{\mathrm{XY}}_{G,\beta} \le \langle s_x s_y\rangle^{\mathrm{Ising}}_{G,K}, \qquad K_e = \operatorname{atanh}\!\left(\frac{I_1(\beta_e)}{I_0(\beta_e)}\right),$$
where $I_n$ denotes the modified Bessel function of the first kind.

Taking $G = B_R = \{-R,\dots,R\}^2 \subset \mathbb{Z}^2$ with uniform coupling $\beta$ and letting $R\to\infty$, Onsager's exact critical inverse temperature $\beta_c^{\mathrm{Ising}} = \frac{1}{2}\ln(1+\sqrt{2})$ (where $\tanh\beta_c^{\mathrm{Ising}} = \sqrt{2}-1$) gives exponential decay of $\langle\sigma_0\cdot\sigma_x\rangle_\beta$ for every $\beta > 0$ satisfying $I_1(\beta)/I_0(\beta) < \sqrt{2}-1$. Hence $\beta_c \ge \beta^*$, where $\beta^*$ is the unique positive root of $I_1(\beta^*)/I_0(\beta^*) = \sqrt{2}-1$, giving
$$\beta_c \ge \beta^* = 0.911658856602529\ldots, \qquad T_c \le \frac{1}{\beta^*} = 1.096901535873507\ldots$$
Certifying $\beta_{\mathrm{lo}} = 911658856602529/10^{15} < \beta^*$ in exact rational arithmetic (`fractions.Fraction`, zero floating point) yields the rigorous enclosure
$$T_c \in \left[0,\ \frac{1096901535873508}{1000000000000000}\right] \approx [0,\ 1.096901535873508],$$
strictly improving the 1980 Aizenman–Simon bound $T_c \le 1/\ln(1+\sqrt{2}) \approx 1.134592657106511$ by $0.037691121\ldots$

---

## Complete Self-Contained Proof

The proof is entirely self-contained apart from two standard facts of 2D Ising statistical mechanics: Griffiths' monotonicity inequality and exponential decay of the two-point function below Onsager's critical inverse temperature $\beta_c^{\mathrm{Ising}} = \frac{1}{2}\ln(1+\sqrt{2})$. Every combinatorial, analytic, and Bessel-function lemma below is proved line by line.

---

### Lemma 1 (Interval-Merging Inequality for Concave Functions)

Let $K \ge 1$, let $p_1,\dots,p_K > 0$, and let $\varphi : [0,\infty)\to\mathbb{R}$ be concave with $\varphi(0)=0$. For any subset $E \subseteq \{1,\dots,K-1\}$, let $\mathcal{P}(E)$ be the partition of $\{1,\dots,K\}$ into maximal contiguous runs connected by edges in $E$ (treating each $r\in E$ as the edge $\{r,r+1\}$), and set
$$\Phi(E) := \sum_{I\in\mathcal{P}(E)} \varphi(P(I)), \qquad P(I) := \sum_{r\in I} p_r.$$
Let $A,B,X,Y \subseteq \{1,\dots,K-1\}$ satisfy:
1. $A\cap B = \emptyset$ and $X\cap Y = \emptyset$,
2. $A\cup B \subseteq X\cup Y$,
3. neither $A$ nor $B$ contains two consecutive integers.

Then $\Phi(A) + \Phi(B) \ge \Phi(X) + \Phi(Y)$.

**Proof.**

*Step 1a (Four-point concavity).* For all $a,b,c \ge 0$,
$$\varphi(a+b) + \varphi(b+c) \ge \varphi(b) + \varphi(a+b+c).$$
If $a+c=0$, equality holds. Otherwise let $\lambda = \frac{c}{a+c}\in[0,1]$; then
$$a+b = \lambda b + (1-\lambda)(a+b+c), \qquad b+c = (1-\lambda)b + \lambda(a+b+c).$$
Applying concavity of $\varphi$ to each identity and adding gives the claim.

*Step 1b (Monotonicity).* Setting $b=0$ in Step 1a with $\varphi(0)=0$ yields $\varphi(a)+\varphi(c)\ge\varphi(a+c)$ for all $a,c\ge 0$. Adding one edge to a set $E\subseteq\{1,\dots,K-1\}$ merges two adjacent blocks $I_1,I_2\in\mathcal{P}(E)$ into $I_1\cup I_2$, changing $\Phi(E)$ by $\varphi(P(I_1)+P(I_2)) - \varphi(P(I_1)) - \varphi(P(I_2)) \le 0$. Thus $E\subseteq E'\implies\Phi(E)\ge\Phi(E')$.

*Step 1c (Telescoping interval bound).* For any interval $I=\{a,a+1,\dots,b\}$ with $1\le a < b \le K$,
$$\sum_{r=a}^{b-1} \varphi(p_r+p_{r+1}) \ge \varphi\!\left(\sum_{r=a}^{b} p_r\right) + \sum_{r=a+1}^{b-1} \varphi(p_r).$$
We induct on $b-a\ge 1$. For $b-a=1$, both sides equal $\varphi(p_a+p_{a+1})$. For $b-a\ge 2$, Step 1a with $u=\sum_{r=a}^{b-2}p_r$, $v=p_{b-1}$, $w=p_b$ gives
$$\varphi\!\left(\sum_{r=a}^{b-1}p_r\right) + \varphi(p_{b-1}+p_b) \ge \varphi(p_{b-1}) + \varphi\!\left(\sum_{r=a}^{b}p_r\right).$$
Adding this to the induction hypothesis for $\{a,\dots,b-1\}$ cancels $\varphi(\sum_{r=a}^{b-1}p_r)$ and completes the induction.

*Step 1d (Componentwise comparison).* Set $X' := X\cap(A\cup B)$ and $Y' := Y\cap(A\cup B)$. Then $X'\cap Y'=\emptyset$, $X'\cup Y' = A\cup B$, and by Step 1b, $\Phi(X)\le\Phi(X')$ and $\Phi(Y)\le\Phi(Y')$. So it suffices to prove $\Phi(A)+\Phi(B)\ge\Phi(X')+\Phi(Y')$.

Decompose $\{1,\dots,K\}$ into the maximal contiguous runs $R_1,\dots,R_s$ of the edge set $U := A\cup B$. Since $\Phi$ is additive across these components, fix one component $R=\{c,c+1,\dots,d\}$ with edge set $E(R)=\{c,c+1,\dots,d-1\}$, and write $A_R=A\cap E(R)$, $B_R=B\cap E(R)$, $X_R=X'\cap E(R)$, $Y_R=Y'\cap E(R)$.
- If $c=d$ (singleton vertex), then $\Phi_R(A_R)+\Phi_R(B_R) = 2\varphi(p_c) = \Phi_R(X_R)+\Phi_R(Y_R)$.
- If $c<d$, then $A_R$ and $B_R$ partition $E(R)$ and neither contains two consecutive integers, so they must alternate along $E(R)$: one equals $\{c,c+2,\dots\}\cap E(R)$ and the other equals $\{c+1,c+3,\dots\}\cap E(R)$. Consequently:
  - each edge $r\in E(R)$ forms a size-$2$ block $\{r,r+1\}$ in either $\mathcal{P}(A_R)$ or $\mathcal{P}(B_R)$,
  - vertex $c$ is a singleton in whichever of $\mathcal{P}(A_R),\mathcal{P}(B_R)$ does not contain edge $c$,
  - vertex $d$ is a singleton in whichever of $\mathcal{P}(A_R),\mathcal{P}(B_R)$ does not contain edge $d-1$,
  - no interior vertex $r\in\{c+1,\dots,d-1\}$ is a singleton in either partition, because $r-1$ and $r$ belong to opposite sets among $A_R,B_R$.
  
  Hence
  $$\Phi_R(A_R) + \Phi_R(B_R) = \varphi(p_c) + \varphi(p_d) + \sum_{r=c}^{d-1}\varphi(p_r+p_{r+1}).$$
  On the other hand, summing Step 1c over all non-singleton blocks $I\in\mathcal{P}(X_R)$ and $J\in\mathcal{P}(Y_R)$ (noting that every edge $r\in E(R)$ lies in exactly one of $X_R,Y_R$) yields
  $$\sum_{r=c}^{d-1}\varphi(p_r+p_{r+1}) \ge \sum_{\substack{I\in\mathcal{P}(X_R)\\ |I|\ge 2}}\varphi(P(I)) + \sum_{\substack{J\in\mathcal{P}(Y_R)\\ |J|\ge 2}}\varphi(P(J)) + \sum_{r\in\mathrm{int}(X_R)\cup\mathrm{int}(Y_R)}\varphi(p_r),$$
  where $\mathrm{int}(E) := \{r\in\{c+1,\dots,d-1\} : r-1\in E \text{ and } r\in E\}$. Since $X_R\sqcup Y_R = E(R)$:
  - an interior vertex $r\in\{c+1,\dots,d-1\}$ is a singleton in $\mathcal{P}(X_R)$ iff $r-1,r\notin X_R$ iff $r\in\mathrm{int}(Y_R)$, and a singleton in $\mathcal{P}(Y_R)$ iff $r\in\mathrm{int}(X_R)$ (and $\mathrm{int}(X_R)\cap\mathrm{int}(Y_R)=\emptyset$);
  - vertex $c$ is a singleton in exactly one of $\mathcal{P}(X_R),\mathcal{P}(Y_R)$ (the one not containing edge $c$);
  - vertex $d$ is a singleton in exactly one of $\mathcal{P}(X_R),\mathcal{P}(Y_R)$ (the one not containing edge $d-1$).
  
  Adding $\varphi(p_c)+\varphi(p_d)$ to both sides therefore produces $\Phi_R(A_R)+\Phi_R(B_R)\ge\Phi_R(X_R)+\Phi_R(Y_R)$. Summing over all components $R_1,\dots,R_s$ finishes the proof. $\blacksquare$

---

### Theorem 2 (One-Dimensional Discrete Prékopa–Leindler Inequality)

*(Due to Klartag–Lehec 2019; proved here from scratch via Lemma 1.)*

Let $f,g,h,k:\mathbb{Z}\to[0,\infty)$ be finitely supported functions such that
$$f(x)\,g(y) \le h\!\left(\left\lfloor\frac{x+y}{2}\right\rfloor\right) k\!\left(\left\lceil\frac{x+y}{2}\right\rceil\right) \qquad \forall x,y\in\mathbb{Z}.$$
Then
$$\left(\sum_{x\in\mathbb{Z}} f(x)\right)\!\left(\sum_{y\in\mathbb{Z}} g(y)\right) \le \left(\sum_{u\in\mathbb{Z}} h(u)\right)\!\left(\sum_{v\in\mathbb{Z}} k(v)\right).$$

**Proof.** Let $F:=\sum_x f(x)$ and $G:=\sum_y g(y)$. If $F=0$ or $G=0$, the inequality is trivial. Assume $F>0$ and $G>0$, and define probability mass functions $\mu(x):=f(x)/F$ and $\nu(y):=g(y)/G$ with cumulative distribution functions $F_\mu(x)=\sum_{z\le x}\mu(z)$ and $F_\nu(y)=\sum_{w\le y}\nu(w)$.

For $t\in(0,1)$, define the left-continuous quantile functions
$$X(t) := \min\{x\in\mathbb{Z} : F_\mu(x)\ge t\}, \qquad Y(t) := \min\{y\in\mathbb{Z} : F_\nu(y)\ge t\}.$$
Since $\mu,\nu$ are finitely supported, let $0=t_0<t_1<\dots<t_K=1$ be the sorted union of the values taken by $F_\mu$ and $F_\nu$ in $[0,1]$. On each open interval $(t_{r-1},t_r)$, $(X(t),Y(t))$ is constant, say $(x_r,y_r)$, and set $p_r := t_r - t_{r-1} > 0$. Then:
- $\sum_{r=1}^K p_r = 1$, $\sum_{r:x_r=x} p_r = \mu(x)$, and $\sum_{r:y_r=y} p_r = \nu(y)$ (since $X(t)=x \iff F_\mu(x-1)<t\le F_\mu(x)$).
- $x_1\le\dots\le x_K$ and $y_1\le\dots\le y_K$, and for each $r\in\{1,\dots,K-1\}$, at least one of $x_{r+1}>x_r$ or $y_{r+1}>y_r$ holds (since $t_r$ is a value of $F_\mu$ or $F_\nu$: if $t_r=F_\mu(x_r)$, then for $t\in(t_r,t_{r+1})$ we have $F_\mu(x_r)<t$, so $X(t)>x_r$; likewise for $F_\nu$).
- Hence $s_r := x_r + y_r$ is **strictly increasing**: $s_1 < s_2 < \dots < s_K$.

Set $m_r := \lfloor s_r/2\rfloor$ and $n_r := \lceil s_r/2\rceil$ (both nondecreasing in $r$), and define the probability mass functions $p_M(u):=\sum_{r:m_r=u} p_r$ and $p_N(v):=\sum_{r:n_r=v} p_r$. Let
$$E_X := \{r : x_r=x_{r+1}\},\quad E_Y := \{r : y_r=y_{r+1}\},\quad E_M := \{r : m_r=m_{r+1}\},\quad E_N := \{r : n_r=n_{r+1}\}$$
as subsets of $\{1,\dots,K-1\}$. We check the hypotheses of Lemma 1 for $(A,B,X,Y)=(E_M,E_N,E_X,E_Y)$:
1. $E_X\cap E_Y=\emptyset$ because $x_{r+1}>x_r$ or $y_{r+1}>y_r$. Also $E_M\cap E_N=\emptyset$ because $m_r+n_r = s_r < s_{r+1} = m_{r+1}+n_{r+1}$.
2. If $r\in E_M$, then $\lfloor s_r/2\rfloor=\lfloor s_{r+1}/2\rfloor$ with $s_r<s_{r+1}$, forcing $s_r$ even and $s_{r+1}=s_r+1$. If $r\in E_N$, then $\lceil s_r/2\rceil=\lceil s_{r+1}/2\rceil$ with $s_r<s_{r+1}$, forcing $s_r$ odd and $s_{r+1}=s_r+1$. In either case $(x_{r+1}-x_r)+(y_{r+1}-y_r)=1$ with nonnegative integer summands, so one summand is $0$, i.e. $r\in E_X\cup E_Y$. Thus $E_M\cup E_N \subseteq E_X\cup E_Y$.
3. If $r\in E_M$, then $s_{r+1}=s_r+1$ is odd, so $r+1\notin E_M$. If $r\in E_N$, then $s_{r+1}=s_r+1$ is even, so $r+1\notin E_N$. Neither $E_M$ nor $E_N$ contains two consecutive integers.

Apply Lemma 1 to the concave function $\varphi(t) := -t\ln t$ (with $\varphi(0):=0$; note $\varphi''(t)=-1/t<0$ for $t>0$). Because $x_r,y_r,m_r,n_r$ are nondecreasing, their level sets are precisely $\mathcal{P}(E_X),\mathcal{P}(E_Y),\mathcal{P}(E_M),\mathcal{P}(E_N)$, so Lemma 1 gives the Shannon-entropy inequality
$$H(p_M) + H(p_N) \ge H(\mu) + H(\nu).$$

Finally, for every $r\in\{1,\dots,K\}$, $p_r>0$ implies $\mu(x_r)>0$ and $\nu(y_r)>0$, hence $h(m_r)k(n_r)\ge f(x_r)g(y_r)>0$, so $h(m_r)>0$ and $k(n_r)>0$. In particular $H:=\sum_u h(u)>0$ and $K':=\sum_v k(v)>0$. Rewriting the hypothesis as
$$\frac{\mu(x_r)\nu(y_r)}{(h(m_r)/H)(k(n_r)/K')} \le \frac{HK'}{FG},$$
taking logarithms, and averaging against $p_r$ gives
$$\begin{aligned}
\ln\frac{HK'}{FG}
&\ge \sum_{r=1}^K p_r \ln\frac{\mu(x_r)}{h(m_r)/H} + \sum_{r=1}^K p_r \ln\frac{\nu(y_r)}{k(n_r)/K'} \\
&= \bigl[H(p_M)-H(\mu)\bigr] + \bigl[H(p_N)-H(\nu)\bigr] \\
&\quad + \sum_{u:p_M(u)>0} p_M(u)\ln\frac{p_M(u)}{h(u)/H} + \sum_{v:p_N(v)>0} p_N(v)\ln\frac{p_N(v)}{k(v)/K'}.
\end{aligned}$$
By Jensen's inequality applied to the convex function $-\ln$,
$$\sum_{u:p_M(u)>0} p_M(u)\ln\frac{p_M(u)}{h(u)/H} = -\sum_{u:p_M(u)>0} p_M(u)\ln\frac{h(u)/H}{p_M(u)} \ge -\ln\!\left(\sum_{u:p_M(u)>0} \frac{h(u)}{H}\right) \ge -\ln 1 = 0,$$
and likewise for $p_N$ and $k/K'$. Combined with $H(p_M)+H(p_N)\ge H(\mu)+H(\nu)$, this yields $\ln(HK'/(FG))\ge 0$, i.e. $FG\le HK'$. $\blacksquare$

---

### Corollary 3 (Multidimensional Discrete Prékopa–Leindler on $\mathbb{Z}^m$)

For every integer $m\ge 1$ and all finitely supported functions $f,g,h,k:\mathbb{Z}^m\to[0,\infty)$ satisfying
$$f(x)\,g(y) \le h\!\left(\left\lfloor\frac{x+y}{2}\right\rfloor\right) k\!\left(\left\lceil\frac{x+y}{2}\right\rceil\right) \qquad \forall x,y\in\mathbb{Z}^m$$
(with floor and ceiling taken coordinatewise), we have
$$\left(\sum_{x\in\mathbb{Z}^m} f(x)\right)\!\left(\sum_{y\in\mathbb{Z}^m} g(y)\right) \le \left(\sum_{u\in\mathbb{Z}^m} h(u)\right)\!\left(\sum_{v\in\mathbb{Z}^m} k(v)\right).$$

**Proof.** Induction on $m$. The base case $m=1$ is Theorem 2. For $m\ge 2$, write $x=(x',i)$ and $y=(y',j)$ with $x',y'\in\mathbb{Z}^{m-1}$ and $i,j\in\mathbb{Z}$, and define the finitely supported marginals
$$\bar f(i):=\sum_{x'\in\mathbb{Z}^{m-1}}f(x',i),\quad \bar g(j):=\sum_{y'\in\mathbb{Z}^{m-1}}g(y',j),\quad \bar h(u):=\sum_{u'\in\mathbb{Z}^{m-1}}h(u',u),\quad \bar k(v):=\sum_{v'\in\mathbb{Z}^{m-1}}k(v',v).$$
For any fixed $(i,j)\in\mathbb{Z}^2$, the $(m-1)$-dimensional slices satisfy
$$f(x',i)\,g(y',j) \le h\!\left(\left\lfloor\frac{x'+y'}{2}\right\rfloor,\left\lfloor\frac{i+j}{2}\right\rfloor\right) k\!\left(\left\lceil\frac{x'+y'}{2}\right\rceil,\left\lceil\frac{i+j}{2}\right\rceil\right)$$
for all $x',y'\in\mathbb{Z}^{m-1}$. By the induction hypothesis in dimension $m-1$,
$$\bar f(i)\,\bar g(j) \le \bar h\!\left(\left\lfloor\frac{i+j}{2}\right\rfloor\right)\bar k\!\left(\left\lceil\frac{i+j}{2}\right\rceil\right) \qquad \forall i,j\in\mathbb{Z}.$$
Applying Theorem 2 to $\bar f,\bar g,\bar h,\bar k$ yields the result. $\blacksquare$

---

### Lemma 4 (Planar Flow-Peak Inequality)

Let $G=(V,E)$ be a finite connected plane graph (embedded in $\mathbb{R}^2$ without crossings), orient each edge $e=(u_e\to v_e)$ arbitrarily, and define the divergence $(\operatorname{div} n)_w := \sum_{e:v_e=w} n_e - \sum_{e:u_e=w} n_e$ for $n\in\mathbb{Z}^E$. Given any capacities $k\in\mathbb{Z}_{\ge 0}^E$ and any $b\in\mathbb{Z}^V$, let
$$F_{G,k}(b) := \#\bigl\{n\in\mathbb{Z}^E : \operatorname{div}(n)=b \text{ and } |n_e|\le k_e \text{ for all } e\in E\bigr\}.$$
Then for all vertices $x,y\in V$,
$$F_{G,k}(\delta_y - \delta_x) \le F_{G,k}(0).$$

**Proof.** If $x=y$ or $F_{G,k}(\delta_y-\delta_x)=0$, the inequality holds trivially (note $0\in\mathbb{Z}^E$ always gives $F_{G,k}(0)\ge 1$). Assume $x\neq y$ and $F_{G,k}(\delta_y-\delta_x)\ge 1$.

Let $F$ be the set of faces of the plane embedding of $G$, with outer face $f_0\in F$. If $|F|=1$ (i.e. $G$ is a tree), then $F_{G,k}(b)\in\{0,1\}$ for every $b$ and $F_{G,k}(0)=1$, so the inequality is immediate. Assume $m := |F|-1 \ge 1$, and identify $\{h:F\to\mathbb{Z}\mid h(f_0)=0\}$ with $\mathbb{Z}^m$ (always keeping $h(f_0)=0$).

For each edge $e\in E$, let $f_e^L, f_e^R\in F$ be the faces immediately to the left and right of $e$ (if $e$ is a bridge, $f_e^L=f_e^R$ and $(d^*h)_e=0$). Define the dual coboundary $(d^*h)_e := h(f_e^L) - h(f_e^R)$.
- *Planar duality bijection.* Around every vertex $w\in V$, ordering incident edges $e_1,\dots,e_d$ counterclockwise with intervening faces $f_1,\dots,f_d$, each edge contributes $h(f_{i-1})-h(f_i)$ to $(\operatorname{div} d^*h)_w$, telescoping to $0$. Conversely, any $n\in\mathbb{Z}^E$ with $\operatorname{div}(n)=0$ integrates along dual paths from $f_0$ to a well-defined $h:F\to\mathbb{Z}$ with $h(f_0)=0$ and $d^*h = n$ (since the signed sum around every dual loop is a sum of vertex divergences, which vanish). Injectivity follows from connectedness of the dual graph $G^*$ (since $G$ is connected) and $h(f_0)=0$. Thus $h\mapsto d^*h$ is a bijection from $\mathbb{Z}^m$ onto $\{n\in\mathbb{Z}^E : \operatorname{div}(n)=0\}$.

*(Note: for the square lattice boxes $B_R = \{-R,\dots,R\}^2$ used below, $F\setminus\{f_0\}$ is simply the $(2R)^2$ unit squares, $B_R$ is $2$-connected with no bridges, and $G^*$ is the $(2R)\times(2R)$ dual grid plus $f_0$, so the duality bijection is elementary.)*

Since $G$ is connected, fix a simple path $P$ from $x$ to $y$, and let $\eta\in\{-1,0,1\}^E$ be $+1$ on edges of $P$ traversed forward, $-1$ on edges of $P$ traversed backward, and $0$ off $P$. Then $\operatorname{div}(\eta) = \delta_y - \delta_x$, so $h\mapsto \eta + d^*h$ is a bijection from $\mathbb{Z}^m$ onto $\{n\in\mathbb{Z}^E : \operatorname{div}(n)=\delta_y-\delta_x\}$.

Define three subsets of $\mathbb{Z}^m$:
$$\begin{aligned}
A &:= \bigl\{h\in\mathbb{Z}^m : |h(f_e^L)-h(f_e^R)+\eta_e|\le k_e\ \forall e\in E\bigr\}, \\
B &:= -A = \bigl\{h'\in\mathbb{Z}^m : |h'(f_e^L)-h'(f_e^R)-\eta_e|\le k_e\ \forall e\in E\bigr\}, \\
C &:= \bigl\{g\in\mathbb{Z}^m : |g(f_e^L)-g(f_e^R)|\le k_e\ \forall e\in E\bigr\}.
\end{aligned}$$
All three sets are finite (since $G^*$ is connected and $h(f_0)=0$, $|h(f)|$ is bounded by the sum of $k_e+|\eta_e|$ along a dual path from $f_0$ to $f$), and by the bijections above,
$$|A| = |B| = F_{G,k}(\delta_y-\delta_x), \qquad |C| = F_{G,k}(0).$$

Take any $h\in A$ and $h'\in B$, and set $g_{\mathrm{fl}} := \lfloor(h+h')/2\rfloor$ and $g_{\mathrm{cl}} := \lceil(h+h')/2\rceil$ coordinatewise on $\mathbb{Z}^m$, extended by $g_{\mathrm{fl}}(f_0)=g_{\mathrm{cl}}(f_0)=0$ (note $\lfloor 0/2\rfloor=\lceil 0/2\rceil=0$, so this holds uniformly on all of $F$). For every edge $e\in E$, let $p := h(f_e^L)+h'(f_e^L)\in\mathbb{Z}$ and $q := h(f_e^R)+h'(f_e^R)\in\mathbb{Z}$. Then the $\eta_e$ terms cancel:
$$|p-q| = \bigl|(h(f_e^L)-h(f_e^R)+\eta_e) + (h'(f_e^L)-h'(f_e^R)-\eta_e)\bigr| \le k_e + k_e = 2k_e.$$
Since $p \le q + 2k_e$ with $k_e\in\mathbb{Z}$, we have
$$\lfloor p/2\rfloor \le \lfloor(q+2k_e)/2\rfloor = \lfloor q/2\rfloor + k_e, \qquad \lceil p/2\rceil \le \lceil(q+2k_e)/2\rceil = \lceil q/2\rceil + k_e.$$
By symmetry ($p\leftrightarrow q$), $|\lfloor p/2\rfloor - \lfloor q/2\rfloor|\le k_e$ and $|\lceil p/2\rceil - \lceil q/2\rceil|\le k_e$ for every edge $e\in E$ (including $k_e=0$). Hence $g_{\mathrm{fl}}\in C$ and $g_{\mathrm{cl}}\in C$.

Therefore the indicator functions $\mathbf{1}_A,\mathbf{1}_B,\mathbf{1}_C,\mathbf{1}_C$ satisfy the hypothesis of Corollary 3 on $\mathbb{Z}^m$:
$$\mathbf{1}_A(h)\,\mathbf{1}_B(h') \le \mathbf{1}_C\!\left(\left\lfloor\frac{h+h'}{2}\right\rfloor\right) \mathbf{1}_C\!\left(\left\lceil\frac{h+h'}{2}\right\rceil\right) \qquad \forall h,h'\in\mathbb{Z}^m.$$
Corollary 3 gives $|A|\cdot|B| \le |C|\cdot|C|$, i.e. $F_{G,k}(\delta_y-\delta_x)^2 \le F_{G,k}(0)^2$, and taking square roots yields $F_{G,k}(\delta_y-\delta_x)\le F_{G,k}(0)$. $\blacksquare$

---

### Lemma 5 (Turán Inequality for Modified Bessel Functions)

For every integer $j\ge 1$ and every real $\beta>0$, the modified Bessel functions $I_n(\beta) = \sum_{m=0}^\infty \frac{(\beta/2)^{2m+n}}{m!(m+n)!}$ satisfy
$$I_j(\beta)^2 > I_{j-1}(\beta)\,I_{j+1}(\beta).$$
In particular, $r_j(\beta) := I_{j+1}(\beta)/I_j(\beta)$ is strictly decreasing in $j\ge 0$, and $0 < r_j(\beta) \le r_0(\beta) = I_1(\beta)/I_0(\beta) < 1$.

**Proof.** Set $z := \beta/2 > 0$. Expanding the absolutely convergent Cauchy products and extracting the coefficient of $z^{2N+2j}$ for each integer $N\ge 0$ gives
$$\begin{aligned}
[z^{2N+2j}]\bigl(I_j(2z)^2 - I_{j-1}(2z)I_{j+1}(2z)\bigr)
&= \sum_{m=0}^N \frac{1}{m!(m+j)!(N-m)!(N-m+j)!} \\
&\quad - \sum_{a=0}^N \frac{1}{a!(a+j-1)!(N-a)!(N-a+j+1)!} \\
&= \frac{1}{N!(N+2j)!}\left[\sum_{m=0}^N \binom{N}{N-m}\binom{N+2j}{m+j} - \sum_{a=0}^N \binom{N}{N-a}\binom{N+2j}{a+j-1}\right].
\end{aligned}$$
By Vandermonde's identity, the two inner sums equal $\binom{2N+2j}{N+j}$ and $\binom{2N+2j}{N+j-1}$, respectively. Setting $M:=N+j\ge 1$, their difference is
$$\binom{2M}{M} - \binom{2M}{M-1} = \frac{1}{M+1}\binom{2M}{M} > 0.$$
Since every power of $z$ in the series has a strictly positive coefficient and $z>0$, we obtain $I_j(\beta)^2 > I_{j-1}(\beta)I_{j+1}(\beta)$.

Finally, from the integral representation $I_n(\beta) = \frac{1}{2\pi}\int_{-\pi}^{\pi} \cos(n\theta)e^{\beta\cos\theta}\,d\theta$, since $\cos\theta\le 1$ with strict inequality almost everywhere and $e^{\beta\cos\theta}>0$, we have $I_1(\beta) < I_0(\beta)$, so $r_0(\beta) < 1$. $\blacksquare$

---

### Theorem 6 (Planar Bessel–Ising Domination)

Let $G=(V,E)$ be a finite connected plane graph with arbitrary edge couplings $\beta_e \ge 0$, and set $t_e := I_1(\beta_e)/I_0(\beta_e)\in[0,1)$ and $K_e := \operatorname{atanh}(t_e)\ge 0$. Then for all vertices $x,y\in V$,
$$\langle\sigma_x\cdot\sigma_y\rangle^{\mathrm{XY}}_{G,\beta} \le \langle s_x s_y\rangle^{\mathrm{Ising}}_{G,K}.$$

**Proof.** If any $\beta_e=0$, then $t_e=K_e=0$ and the edge is absent from both models (and if $x,y$ are disconnected, both correlations are $0$); by working on connected components we may assume $\beta_e>0$ for all $e\in E$, so $0<t_e<1$. Fix an arbitrary orientation of $E$.

*XY Fourier expansion.* By the Jacobi–Anger expansion $e^{\beta_e\cos(\phi_v-\phi_u)} = \sum_{n_e\in\mathbb{Z}} I_{n_e}(\beta_e)e^{in_e(\phi_v-\phi_u)}$ (with $I_{-n}=I_n>0$ and $\sum_{n\in\mathbb{Z}} I_n(\beta_e)=e^{\beta_e}<\infty$), Fubini's theorem gives
$$Z^{\mathrm{XY}}_{G,\beta} = \int_{[-\pi,\pi]^V} \prod_{e\in E} e^{\beta_e\cos(\phi_{v_e}-\phi_{u_e})}\,\frac{d\phi}{(2\pi)^{|V|}} = \sum_{\substack{n\in\mathbb{Z}^E\\ \operatorname{div}(n)=0}} \prod_{e\in E} I_{n_e}(\beta_e),$$
and, since $\sigma_x\cdot\sigma_y = \cos(\phi_x-\phi_y) = \operatorname{Re}(e^{i(\phi_x-\phi_y)})$ and the measure is real,
$$Z^{\mathrm{XY}}_{G,\beta}\,\langle\sigma_x\cdot\sigma_y\rangle^{\mathrm{XY}}_{G,\beta} = \sum_{\substack{n\in\mathbb{Z}^E\\ \operatorname{div}(n)=\delta_y-\delta_x}} \prod_{e\in E} I_{n_e}(\beta_e).$$

*Ising high-temperature expansion.* Using $e^{K_e s_u s_v} = (\cosh K_e)\sum_{m_e\in\{0,1\}} t_e^{m_e}(s_u s_v)^{m_e}$ and summing over $s\in\{\pm 1\}^V$ yields (with normalized partition function $\widetilde Z^{\mathrm{I}}_{G,K}>0$)
$$\widetilde Z^{\mathrm{I}}_{G,K} = \sum_{\substack{m\in\{0,1\}^E\\ \operatorname{div}_2(m)=0}} \prod_{e\in E} t_e^{m_e}, \qquad \widetilde Z^{\mathrm{I}}_{G,K}\,\langle s_x s_y\rangle^{\mathrm{I}}_{G,K} = \sum_{\substack{m\in\{0,1\}^E\\ \operatorname{div}_2(m)\equiv\delta_y-\delta_x}} \prod_{e\in E} t_e^{m_e},$$
where $\operatorname{div}_2(m)_w := \sum_{e\ni w} m_e \pmod 2$ and congruences are taken modulo $2$.

*Symmetric-difference bijection.* The desired inequality $\langle\sigma_x\cdot\sigma_y\rangle^{\mathrm{XY}}_{G,\beta} \le \langle s_x s_y\rangle^{\mathrm{I}}_{G,K}$ is equivalent to
$$\sum_{\substack{\operatorname{div}(n)=\delta_y-\delta_x\\ \operatorname{div}_2(m)=0}} \prod_{e\in E} I_{n_e}(\beta_e)\,t_e^{m_e} \le \sum_{\substack{\operatorname{div}(n)=0\\ \operatorname{div}_2(m)\equiv\delta_y-\delta_x}} \prod_{e\in E} I_{n_e}(\beta_e)\,t_e^{m_e}.$$
Change variables from $(n,m)\in\mathbb{Z}^E\times\{0,1\}^E$ to $(n,S)\in\mathbb{Z}^E\times\{0,1\}^E$ via $S_e := m_e \oplus (n_e\bmod 2)$, with inverse $m_e = S_e\oplus(n_e\bmod 2)$. Since $\operatorname{div}_2(S) \equiv \operatorname{div}_2(m) + \operatorname{div}(n) \pmod 2$, the condition on $S$ is $\operatorname{div}_2(S)\equiv\delta_y-\delta_x\pmod 2$ on **both** sides. Thus, by Tonelli's theorem (all summands are strictly positive), it suffices to prove that for every fixed $S\in\{0,1\}^E$,
$$\sum_{\operatorname{div}(n)=\delta_y-\delta_x} \prod_{e\in E} w_e^{(S_e)}(n_e) \le \sum_{\operatorname{div}(n)=0} \prod_{e\in E} w_e^{(S_e)}(n_e),$$
where
$$w_e^{(0)}(n) := I_n(\beta_e)\,t_e^{n\bmod 2}, \qquad w_e^{(1)}(n) := I_n(\beta_e)\,t_e^{1-(n\bmod 2)}.$$

*Monotonicity and layer-cake decomposition.* Both $w_e^{(0)}$ and $w_e^{(1)}$ are even, positive, and tend to $0$ as $|n|\to\infty$. By Lemma 5, $r_j(\beta_e) = I_{j+1}(\beta_e)/I_j(\beta_e) \le t_e < 1 < 1/t_e$ for all $j\ge 0$. Checking all four parity cases for $q\in\mathbb{Z}_{\ge 0}$:
- $w_e^{(0)}(2q) = I_{2q} \ge t_e I_{2q+1} = w_e^{(0)}(2q+1)$ since $r_{2q}\le t_e < 1/t_e$,
- $w_e^{(0)}(2q+1) = t_e I_{2q+1} \ge I_{2q+2} = w_e^{(0)}(2q+2)$ since $r_{2q+1}\le t_e$,
- $w_e^{(1)}(2q) = t_e I_{2q} \ge I_{2q+1} = w_e^{(1)}(2q+1)$ since $r_{2q}\le t_e$ (equality at $q=0$),
- $w_e^{(1)}(2q+1) = I_{2q+1} \ge t_e I_{2q+2} = w_e^{(1)}(2q+2)$ since $r_{2q+1}\le t_e < 1/t_e$.

Hence both $w_e^{(0)}$ and $w_e^{(1)}$ are nonincreasing on $\mathbb{Z}_{\ge 0}$. Writing $\alpha_{e,k}^{(s)} := w_e^{(s)}(k) - w_e^{(s)}(k+1) \ge 0$, telescoping gives $w_e^{(s)}(n) = \sum_{k=0}^\infty \alpha_{e,k}^{(s)}\,\mathbf{1}_{|n|\le k}$ for every $n\in\mathbb{Z}$. Expanding the product over $e\in E$ and applying Tonelli's theorem gives
$$\sum_{\operatorname{div}(n)=b} \prod_{e\in E} w_e^{(S_e)}(n_e) = \sum_{k\in\mathbb{Z}_{\ge 0}^E} \left(\prod_{e\in E} \alpha_{e,k_e}^{(S_e)}\right) F_{G,k}(b).$$
Since every coefficient $\prod_e \alpha_{e,k_e}^{(S_e)} \ge 0$, Lemma 4 gives term-by-term domination for $b=\delta_y-\delta_x$ vs $b=0$. Summing over $S$ completes the proof. $\blacksquare$

---

### Theorem 7 (Certified Upper Bound on $T_c$ of the Square-Lattice XY Model)

For every finite box $B_R = \{-R,\dots,R\}^2 \subset \mathbb{Z}^2$ with free boundary conditions, uniform coupling $\beta>0$, and any $x\in B_R$, Theorem 6 gives
$$\langle\sigma_0\cdot\sigma_x\rangle^{\mathrm{XY}}_{B_R,\beta} \le \langle s_0 s_x\rangle^{\mathrm{Ising}}_{B_R,K}, \qquad K = \operatorname{atanh}\!\left(\frac{I_1(\beta)}{I_0(\beta)}\right).$$
By Griffiths' second inequality for the Ising model, $\langle s_0 s_x\rangle^{\mathrm{Ising}}_{B_R,K} \le \langle s_0 s_x\rangle^{\mathrm{Ising}}_{\mathbb{Z}^2,K}$. Taking $R\to\infty$ gives
$$\langle\sigma_0\cdot\sigma_x\rangle^{\mathrm{XY}}_{\mathbb{Z}^2,\beta} \le \langle s_0 s_x\rangle^{\mathrm{Ising}}_{\mathbb{Z}^2,K}.$$
For the 2D nearest-neighbour Ising model on $\mathbb{Z}^2$, the critical inverse temperature is $\beta_c^{\mathrm{Ising}} = \frac{1}{2}\ln(1+\sqrt{2})$ (Onsager 1944; sharpness of exponential decay for all $K < \beta_c^{\mathrm{Ising}}$, e.g. Aizenman–Barsky–Fernández 1987, Duminil-Copin–Tassion 2016). Since
$$\tanh\beta_c^{\mathrm{Ising}} = \frac{(1+\sqrt{2})-1}{(1+\sqrt{2})+1} = \frac{\sqrt{2}}{2+\sqrt{2}} = \sqrt{2}-1,$$
every $\beta>0$ satisfying $I_1(\beta)/I_0(\beta) < \sqrt{2}-1$ satisfies $K < \beta_c^{\mathrm{Ising}}$, and therefore exhibits exponential decay of $\langle\sigma_0\cdot\sigma_x\rangle^{\mathrm{XY}}_{\mathbb{Z}^2,\beta}$.

Moreover, $\beta\mapsto I_1(\beta)/I_0(\beta) = \mathbb{E}_\beta[\cos\theta]$ is strictly increasing on $[0,\infty)$ (its derivative is $\operatorname{Var}_\beta(\cos\theta)>0$), rises from $0$ to $1$, and therefore crosses $\sqrt{2}-1$ at a unique $\beta^*>0$. Thus $\beta_c \ge \beta^*$ and $T_c \le 1/\beta^*$.

*(Remark: Theorem 6 applies identically to any planar lattice with a known Ising critical point, e.g., triangular and honeycomb lattices, improving the Aizenman–Simon bound there as well.)*

---

## Exact Rational Certification (`run.py`)

For any rational $\beta>0$, $n\in\{0,1\}$, and integer $N\ge 0$ with $r_{n,N} := \frac{(\beta/2)^2}{(N+1)(N+n+1)} < 1$, the power series terms $t_{n,k} = \frac{(\beta/2)^{2k+n}}{k!(k+n)!}$ satisfy $t_{n,k+1}/t_{n,k} \le r_{n,N}$ for all $k\ge N$. Comparing the tail $\sum_{k>N} t_{n,k}$ to a geometric series gives exact rational bounds:
$$S_n(\beta;N) := \sum_{k=0}^N t_{n,k} \;\le\; I_n(\beta) \;\le\; S_n(\beta;N) + t_{n,N}\frac{r_{n,N}}{1-r_{n,N}} =: U_n(\beta;N).$$
Setting $R_{\mathrm{hi}} := U_1(\beta;N)/S_0(\beta;N) \in \mathbb{Q}_{>0}$, the condition $I_1(\beta)/I_0(\beta) < \sqrt{2}-1$ is certified with zero floating-point arithmetic by checking the exact rational inequality
$$(R_{\mathrm{hi}} + 1)^2 < 2.$$
`run.py` bisects $\beta^*$ in exact `fractions.Fraction` arithmetic (56 iterations from $[9/10,\,92/100]$ with 28 series terms, then re-certified with 36 series terms), obtaining:
- $\beta_{\mathrm{lo}} = \dfrac{911658856602529}{10^{15}} < \beta^*$,
- $\beta_{\mathrm{hi}} = \dfrac{91165885660253}{10^{14}} > \beta^*$,
- $T_{\mathrm{hi}} = \dfrac{1096901535873508}{10^{15}} \ge \dfrac{1}{\beta_{\mathrm{lo}}} > \dfrac{1}{\beta^*} \ge T_c$.

The script is pure Python stdlib, deterministic, uses zero floating point in any proof assertion, completes in $<0.05\,\mathrm{s}$, and falls back safely to the published Aizenman–Simon bound `["0", "11346/10000"]` if any assertion fails.

## Verification

- `submission/run.py` also verifies the exact Vandermonde–Catalan identity of Lemma 5 for $j=1,\dots,5$, $N=0,\dots,6$.
- An independent zero-code-reuse verifier (`work/verify_independent.py`) checks the enclosure with 80-digit `Decimal` arithmetic, brute-force checks Lemma 4 on $2\times 2$ and $2\times 3$ grids with heterogeneous capacities, verifies Theorem 6 numerically on $C_4$ and $2\times 3$ boxes, tests Lemma 1 and Theorem 2 across thousands of random instances, and runs 6 negative controls.

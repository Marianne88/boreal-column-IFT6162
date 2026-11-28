# Colonne de sol boréale différentiable : planifier la gestion d'un peuplement pour protéger le pergélisol

Prototype de départ pour le projet IFT6162 de Marianne (automne 2026).

L'idée : BoreaRL ([Dsouza et al., ICLR 2026](https://arxiv.org/abs/2509.19846)) réduit le sol à deux noeuds et calcule la récompense de dégel à partir d'un flux de chaleur approximatif. C'est justement la partie du problème la moins fiable et celle où les méthodes de l'article échouent. Ici, on remplace ce sol par une vraie colonne 1D avec gel et dégel, écrite en JAX pour qu'elle soit différentiable, et on s'en sert comme modèle pour faire ce qu'on voit dans le cours : optimisation de trajectoire, iLQR, MPC.

Tout tourne sur un portable (CPU), en quelques minutes par expérience.

---

## 0. Installation et ordre d'exécution

```bash
pip install -r requirements.txt
cd scripts
python 00_checks.py     # convergence de Newton, conservation de l'énergie, gradients vs différences finies
python 01_physics.py    # figures 1 et 2 : la physique et l'effet du peuplement sur le dégel
python 02_trajopt.py    # figure 3 : plan de 50 ans par single shooting (~3 min)
```

Le code est dans `bcc/` :

| fichier | contenu |
|---|---|
| `soil.py` | la colonne de sol : enthalpie, pas implicite journalier, Newton tridiagonal, épaisseur de la couche active |
| `forest.py` | couplage surface (rayonnement, neige, canopée) et dynamique du peuplement (tiges, biomasse, LAI, plantation/éclaircie) |
| `forcing.py` | climat journalier synthétique pour deux sites (froid et chaud), avec bruit météo et tendance de réchauffement |
| `model.py` | le système dynamique annuel `x_{t+1} = f(x_t, u_t, w_t)` et les rollouts |
| `planners.py` | single shooting (fourni) ; iLQR et MPC (à écrire, voir section 5) |

Lis d'abord `soil.py` et `model.py` : ce sont eux que tu vas modifier.

---

## 1. La physique du sol

### 1.1 L'équation

Le pergélisol est un sol qui reste sous 0 °C au moins deux années de suite. Au-dessus, la **couche active** dégèle chaque été et regèle chaque hiver. Son épaisseur maximale de l'année (ALT, *active-layer thickness*) est la quantité qu'on veut garder *petite* : quand elle augmente d'une année à l'autre, du carbone gelé depuis des milliers d'années devient disponible pour les microbes.

La température du sol obéit à l'équation de la chaleur 1D, avec la profondeur `z` vers le bas. Ce qui la rend intéressante, c'est l'eau des pores : pour dégeler 1 m³ de sol qui contient 35 % d'eau, il faut fournir environ 1,2 × 10⁸ J de chaleur latente, soit autant que pour réchauffer ce même sol de 50 °C. C'est un **problème de Stefan** : la frontière gel / dégel avance lentement parce qu'elle consomme de la chaleur latente.

La façon robuste de l'écrire est en **enthalpie** `H` (J/m³), qui compte à la fois la chaleur sensible et la chaleur latente :

```math
\frac{\partial H}{\partial t} = \frac{\partial}{\partial z}\left( k(H)\, \frac{\partial T}{\partial z} \right), \qquad T = T(H)
```

`T(H)` est linéaire par morceaux (voir `soil.temperature`) :

- gelé (`H ≤ 0`) : pente `1/C_gelé`
- zone de transition entre −0,5 °C et 0 °C : la chaleur latente est libérée linéairement, donc la pente est minuscule (capacité apparente ~ 2 × 10⁸ J/m³/K)
- dégelé : pente `1/C_dégelé`

La conductivité `k` dépend aussi de l'état : la glace conduit mieux que l'eau. Dans la couche organique (mousse, tourbe), `k` passe de 0,25 W/m/K dégelée à 0,9 W/m/K gelée. Le sol laisse donc mieux sortir le froid en hiver qu'il ne laisse entrer la chaleur en été : c'est le *thermal offset*, un des mécanismes qui protègent le pergélisol.

### 1.2 La discrétisation

- **Volumes finis** sur 30 cellules, de 5 cm près de la surface à 3,4 m en profondeur (25 m au total, grille géométrique). Le bilan d'énergie d'une cellule `i` : ce qui entre par le haut moins ce qui sort par le bas.
- Entre deux cellules, la conductance est la **moyenne harmonique** (deux résistances thermiques en série).
- **Pas de temps d'un jour, implicite** (Euler arrière). Un pas explicite serait instable : il faudrait des dizaines de sous-pas par jour pour les cellules minces du dessus.
- À chaque jour, on résout le résidu `R(H) = H − H_veille − Δt/Δz · (flux entrant − flux sortant) = 0` par **Newton**. Comme `T` dépend de `H` cellule par cellule, la jacobienne est tridiagonale : un solveur tridiagonal coûte O(n).
- **Correction de changement de phase** : la pente de `T(H)` change brutalement aux points de gel et de dégel, et Newton dépasse la cible quand une cellule traverse un de ces points. On arrête la cellule au point de changement de phase pour cette itération (Swaminathan et Voller, 1992). Sans cette correction, Newton ne convergeait pas au début du dégel printanier.
- Les itérations de Newton sont déroulées (6 par jour) à l'intérieur d'un `lax.scan` sur les 365 jours, donc `jax.grad` et `jax.jacfwd` traversent toute l'année.

`00_checks.py` vérifie trois choses à refaire après chaque modification : le résidu de Newton, la conservation de l'énergie sur un an (l'écart est de l'ordre de 0,002 W/m², à comparer au flux géothermique de 0,06 W/m²) et les gradients contre des différences finies.

### 1.3 Les conditions aux limites

- **En bas** : flux géothermique de 0,06 W/m².
- **En haut** : condition de Robin. Le sol « voit » une température de forçage `T_sa` à travers une résistance :

```math
q_{\text{surface}} = \frac{T_{sa} - T_1}{1/h + d_{\text{neige}}/k_{\text{neige}} + \Delta z_1 / (2 k_1)}
```

`T_sa` est la **température sol-air**, un concept d'ingénierie du bâtiment : la température de l'air, corrigée par le rayonnement net au sol divisé par le coefficient d'échange `h`. La neige ajoute une résistance `d/k`, ce qui l'isole. Sous la neige, `T_sa` est plafonnée à 0 °C : la surface d'un manteau qui fond ne dépasse pas 0 °C.

### 1.4 L'épaisseur de la couche active

`soil.thaw_depth` donne l'épaisseur de sol dégelé reliée à la surface, dans les 5 premiers mètres. Chaque cellule compte pour sa fraction liquide fois son épaisseur, mais seulement si toutes les cellules au-dessus sont (presque) entièrement dégelées. Ainsi, la cellule où se trouve le front fait avancer la profondeur de façon continue pendant qu'elle fond, et un pergélisol « chaud » sous le front (dans l'intervalle de gel, partiellement liquide, mais sous 0 °C) ne compte pas comme dégelé. L'ALT de l'année est le maximum de cette profondeur sur les 365 jours. Une première version additionnait simplement la fraction liquide de toutes les cellules : au site chaud, elle comptait le pergélisol à −0,3 °C comme à moitié dégelé et surestimait l'ALT de plus d'un mètre. C'est le genre d'erreur à chercher quand un résultat paraît trop beau ou trop dramatique.

---

## 2. Le couvert forestier : pourquoi le signe de l'effet sur le dégel n'est pas évident

C'est le coeur scientifique du projet. Un peuplement agit sur le sol par plusieurs chemins qui vont en sens contraires :

| effet | sens | dans le code (`forest.surface`) |
|---|---|---|
| ombrage en été | refroidit | transmission `exp(−0,5 · LAI)` du rayonnement solaire |
| interception de la neige par les conifères | refroidit (neige plus mince) | `intercept_max`, `intercept_lai` |
| fonte plus tardive sous couvert | refroidit au printemps | facteur de fonte réduit par l'ombrage |
| rayonnement infrarouge de la canopée vers le sol | réchauffe | la canopée remplace un ciel « froid » |
| canopée foncée chauffée par le soleil (conifères) | réchauffe | `dT_can`, albédo 0,08 vs 0,17 |
| neige moins dense et plus isolante sous les arbres | réchauffe en hiver | densité de 330 (toundra) à 250 kg/m³ (forêt), conductivité de Sturm et al. (1997) |

Le résultat dépend du climat et des espèces (figure 2). Au site froid, le peuplement change à peine l'ALT : la gestion a peu de levier. Au site chaud, avec un réchauffement de 2,5 °C, un peuplement dense de conifères fait passer la couche active de 1,4 m (toundra ouverte) à près de 4 m, alors que les feuillus protègent mieux le pergélisol que la toundra (1,2 m). C'est cohérent avec ce qu'on lit dans [Stuenzi et al. (2021)](https://doi.org/10.1088/1748-9326/ac153d) : l'effet de la densité sur la température du sol change de signe selon le climat local, et les couverts de feuillus donnent des sols plus froids que les conifères.

**Attention : aucun de ces paramètres n'est calibré.** Ils sont plausibles et documentés dans `ForestParams`, mais ce sont exactement les quantités sur lesquelles la littérature ne s'entend pas ([Dsouza et al., 2025](https://doi.org/10.1038/s41467-025-56699-9) écrivent que l'effet de la végétation sur la couche active « remains unclear »). C'est une des pistes du projet (section 5).

### Le peuplement

Deux espèces (conifères, feuillus), chacune décrite par une densité de tiges (tiges/ha) et une biomasse (kg C/m²).

- `LAI = LAI_max · (1 − exp(−B/2)) · (1 − exp(−N/400))` : il faut à la fois de la biomasse et assez de tiges pour fermer le couvert. Les feuillus n'ont de feuilles qu'entre les jours 150 et 265.
- Croissance annuelle : production primaire nette = efficacité d'utilisation de la lumière × rayonnement absorbé pendant les jours où il fait plus de 3 °C, moins un renouvellement proportionnel à la biomasse et une mortalité qui augmente avec la densité (compétition).
- Action `u ∈ [−1, 1]²` par espèce et par année : `+1` plante 100 tiges/ha, `−1` en coupe 100. La biomasse coupée est créditée à 70 % (produits du bois).

Ce modèle de peuplement est volontairement simple, et l'optimiseur sait en exploiter les failles (voir section 6).

---

## 3. Le problème de commande

| | |
|---|---|
| état `x_t` | tiges et biomasse des deux espèces, neige au 1er janvier, enthalpie des 30 cellules (35 dimensions) |
| commande `u_t` | plantation / éclaircie de conifères et de feuillus, une fois par an |
| perturbation `w_t` | une année de météo journalière (température, rayonnement, précipitations) |
| dynamique | `x_{t+1} = f(x_t, u_t, w_t)` : 365 pas journaliers de la colonne, puis la croissance |
| horizon | 50 ans, avec un réchauffement de 0,05 °C/an (https://www.canada.ca/fr/environnement-changement-climatique/services/indicateurs-environnementaux/changements-temperature.html) |

L'objectif à maximiser :

```math
J = \sum_{t=0}^{T-1} \Big( w_C\, \Delta C_t \;-\; \tfrac{w_T}{2}\, \mathrm{ALT}_t^2 \;-\; w_E \,\lVert u_t \rVert^2 \Big)
```

`ΔC_t` est le carbone gagné dans l'année (emmagasiné dans les arbres), la pénalité sur l'ALT est quadratique (un dommage convexe), et `w_E` est le coût de planter ou de couper. On paramètre `u = tanh(v)` pour que `v` soit libre.

Contrairement à BoreaRL, la décision est continue et la récompense de dégel est une épaisseur physique, pas un flux approximatif.

---

## 4. Ce que le prototype montre déjà

### Figure 1 : la physique
![](figures/01_physics.png)

À gauche, l'enveloppe annuelle des températures avec la profondeur (la « courbe en trompette » classique du pergélisol). À droite, la profondeur de dégel et la neige au cours d'une année. Au site froid, l'ALT est d'environ 0,5 m ; au site chaud, d'environ 0,85 m.

### Figure 2 : le levier de la gestion dépend du site
![](figures/02_leverage.png)

ALT après 40 ans pour des peuplements fixes, aujourd'hui (trait plein) et avec 2,5 °C de plus (tirets).

### Figure 3 : optimisation de trajectoire
![](figures/03_trajopt.png)

Site chaud, 50 ans, `w_T = 0,05`, prévision déterministe (climatologie et tendance). Le single shooting fait de la montée de gradient (Adam) sur les 100 variables du plan, avec le gradient obtenu par rétropropagation à travers 50 × 365 pas journaliers.

Le plan optimisé stocke beaucoup plus de carbone que les règles fixes (4,7 kg C/m², contre 2,7 pour « planter des conifères au maximum »), avec une ALT finale de 1,57 m : un peu plus que « ne rien faire » (1,48 m), nettement plus que « planter des feuillus » (1,16 m). Avec `w_T = 0,05`, il accepte donc un peu de dégel en échange du carbone. Il plante les deux espèces au début, éclaircit les conifères vers les années 15 à 22, puis les feuillus vers les années 27 à 34. La section 6 explique pourquoi l'éclaircie rapporte autant dans ce modèle.

---

## 5. Ton projet

Le prototype te donne le modèle (la partie « simulateur étendu ») et un premier planificateur. La commande, c'est à toi. Les tâches 1 et 2 sont le minimum et se font sur le modèle simplifié. La tâche 3 transporte la commande sur un vrai site (section 7) : c'est elle qui fait l'intérêt du projet. Les tâches 4 et 5 sont optionnelles.

**Tâche 1 : iLQR.** Écris `planners.ilqr` (la docstring donne la marche à suivre). Compare-le au single shooting : temps de calcul, qualité de la solution, sensibilité à l'initialisation, aux deux sites et pour plusieurs poids `w_T`. Que valent les gains de rétroaction `K`, et pourquoi sont-ils nuls quand `w_T = 0` ?

**Tâche 2 : MPC, et ce que vaut la rétroaction.** Écris `planners.mpc` (horizon glissant : chaque année, observer l'état, replanifier, appliquer la première action). Compare trois façons d'agir : le plan calculé une fois au départ (boucle ouverte), le MPC, et un planificateur « clairvoyant » qui connaîtrait l'avenir. Fais-le dans deux situations :
- le vrai système a de la météo bruitée, alors que le planificateur ne connaît que la climatologie et la tendance (`forcing.scenario` avec et sans bruit) ;
- le vrai système a une autre physique que le modèle du planificateur, par exemple `rho_snow_forest = 300` au lieu de 250 (paramètre `p_true`).

Dans quel cas la rétroaction vaut-elle quelque chose, et pourquoi ?

**Tâche 3 : la commande sur un vrai site.** La section 7 décrit une version du modèle calibrée sur des mesures près d'Umiujaq. Là-bas, la végétation agit sur le sol surtout par la neige qu'elle retient. Pose le problème de commande sur ce modèle :
- l'action : chaque année, la fraction \( u_t \in [0,1] \) d'arbustes moyens sur un site à lichens. Interpole les paramètres du site entre LLS (\( u = 0 \)) et MS (\( u = 1 \)) : neige retenue (en log), `lai`, `d_org`, `evap`. Tu peux aussi permettre de retenir moins de neige que LLS (clôtures à neige, déneigement), comme on le fait sur certains remblais routiers ;
- le climat : la météo de 2014 à 2024 répétée, avec une tendance de réchauffement (argument `warming` de `tasiapik.simulate`, et la nappe qui se réchauffe autant) ;
- l'objectif : par exemple la température moyenne à 1 m sur la dernière décennie, ou les degrés-jours de dégel à 1 m, plus un coût pour chaque changement de couvert. Avec les paramètres de LLS, la météo actuelle donne déjà un peu plus de 0 °C en moyenne à 1 m : la question est de combien le sol se réchauffe et de ce que la végétation y change ;
- écris une fonction de transition annuelle (état : `H`, `D` et la neige de la station) pour réutiliser ton iLQR et ton MPC des tâches 1 et 2 ;
- la calibration laisse une incertitude réelle sur la neige retenue (matrice `cov` dans `results/tasiapik_fit.npz`). Compare le plan nominal à un plan optimisé sur des tirages de l'a posteriori, puis le MPC à la boucle ouverte quand la neige retenue varie d'un hiver à l'autre dans le vrai système (c'est la principale erreur du modèle calibré).

**Tâche 4 (optionnelle) : le compromis carbone / dégel.** Sur le modèle simplifié, balaie `w_T` et trace, pour chaque site, le carbone gagné contre l'ALT de la dernière décennie. Ajoute des politiques constantes en gris pour comparer. Puis formule le problème autrement : maximiser le carbone sous la contrainte `ALT ≤ seuil` (chaque année, ou en moyenne sur la dernière décennie), par une méthode de lagrangien augmenté. Les deux formulations donnent-elles le même front ? Laquelle correspond à la façon dont un gestionnaire pose la question ?

**Tâche 5 (optionnelle) : robustesse à la physique incertaine.** La section 2 liste les paramètres sur lesquels la littérature ne s'entend pas. Tire-les dans des plages raisonnables (au moins `rho_snow_forest`, `intercept_max`, `eps_sky`, `alb_conifer`). Pour chaque politique (règles simples, plan nominal, MPC, plan robuste), rapporte la performance moyenne et le pire cas. Pour le plan robuste, optimise sur plusieurs tirages à la fois : la moyenne (`jax.vmap` sur les tirages), puis le pire cas ou un CVaR. Est-ce que la conclusion « feuillus plutôt que conifères au site chaud » survit ?

**Calendrier suggéré jusqu'à l'affiche du 3 décembre.**
- 7 au 12 nov. : faire rouler les scripts, changer un paramètre à la fois dans `ForestParams` et comprendre l'effet sur la figure 2. Tâche 1.
- 13 au 19 nov. : tâche 2. Télécharger les données de Tasiapik et refaire la calibration (section 7).
- 20 au 30 nov. : tâche 3.
- 1 au 3 déc. : l'affiche.

Pour le site web interactif, `viz/tasiapik_export.py` produit une page à partir de la calibration ; tu peux y ajouter tes résultats de commande.

---

## 6. Pièges connus et limites

- **L'optimiseur exploite le modèle de peuplement.** Le plan de la figure 3 plante beaucoup tôt puis éclaircit, probablement parce que la mortalité par compétition détruit de la biomasse et que le bois coupé est crédité à 70 %. Vérifie-le en mettant `hwp_frac = 0` ou `crowd_mort = 0`. C'est une conséquence du modèle, pas une recommandation sylvicole. Une bonne habitude : chaque fois que l'optimiseur trouve quelque chose de surprenant, chercher quelle hypothèse du modèle il exploite. *effectivement quand crwod_mort = 0 il n'y a aucun deboisement*
- **Optima locaux.** Le problème n'est pas convexe, et le résultat dépend de l'initialisation. Essaie plusieurs départs, ou la continuation (balayer `w_T` en partant chaque fois de la solution précédente), avant de conclure qu'une méthode est meilleure qu'une autre.
- **Climat synthétique et couvert simplifié.** Le modèle simplifié tourne sur un climat synthétique, et son couvert ne capte pas la neige soufflée par le vent. À Tasiapik, c'est l'effet dominant de la végétation sur le sol (section 7) : garde-le en tête en interprétant les tâches 1, 2, 4 et 5.
- **Pas de feux, pas de régénération naturelle, pas de couche organique dynamique.** Après un feu, la perte de la couche organique augmente beaucoup l'ALT ; c'est absent ici. *Un seul feu à Tasiapik entre 2000 et 2024, pas un facteur déterminant dans le passe*
- **Le carbone du sol n'est pas modélisé.** On pénalise l'ALT directement. Une version plus juste convertirait l'augmentation d'ALT en carbone relâché, pour avoir un seul objectif climatique.
- **Newton n'est pas résolu à la précision machine** (6 itérations par jour). L'erreur sur l'ALT est de l'ordre du dixième de millimètre sur 50 ans, mais il faut la revérifier si tu changes la grille ou le pas de temps.
- **Le gradient passe par les itérations de Newton déroulées.** Une alternative plus propre et moins coûteuse en mémoire est la différentiation implicite (théorème des fonctions implicites au point fixe de chaque pas).
- **Coût** : un gradient sur 50 ans prend environ 1 s sur CPU. Pour beaucoup de tirages, `jax.vmap` sur les scénarios aide.

## 7. Un vrai site : la vallée de Tasiapik (Umiujaq, Nunavik)

`bcc/tasiapik.py` branche la même colonne de sol sur des mesures : quatre profils de température du sol à moins de 200 m les uns des autres (lichens et herbes LH, lichens et arbustes bas LLS, arbustes moyens MS, pessière T ; de 10 cm à 4 m, de 2014 à 2018, Nordicana D70), forcés par la météo de la station CEN de la vallée, complétée par ERA5 avant 2012.

Ce qui change par rapport au modèle simplifié :

- les coefficients du sol, de la neige et du couvert forment un vecteur de paramètres \( z \) (29 composantes, transformées log ou logit), et toute la simulation est différentiable par rapport à \( z \) ;
- chaque site retient une fraction de la neige mesurée à la station (le vent la redistribue vers les arbustes et les arbres). C'est ce paramètre qui explique l'essentiel des écarts entre sites ;
- l'eau de fonte qui s'infiltre dans le sable gelé y regèle et libère sa chaleur latente : c'est le plateau à 0 °C de chaque printemps, que la conduction seule ne produit pas. La glace regelée est suivie et doit refondre plus tard ;
- sous la nappe, l'eau souterraine qui circule ramène le sol vers sa propre température (les profils sont dans des piézomètres d'un aquifère sableux ; voir Dagenais et al. 2020).

La calibration (`scripts/06_calibrate.py`) fait des moindres carrés non linéaires par Levenberg-Marquardt, avec une jacobienne en mode direct (`jax.jacfwd`) à travers environ 5 100 pas journaliers par site et un a priori gaussien sur \( z \). Les résidus journaliers sont très autocorrélés (\( \rho \approx 0{,}95 \) d'un jour à l'autre) : leur variance est gonflée d'un facteur \( (1+\rho)/(1-\rho) \) et les capteurs d'un même profil comptent comme une seule information, sinon l'a posteriori de Laplace, \( (J^\top J)^{-1} \), est beaucoup trop étroit. Calibration de juillet 2014 à juin 2017, validation sur l'hiver 2017-2018 : erreur quadratique moyenne de 0,83 °C (LLS), 1,04 °C (MS) et 0,71 °C (pessière), contre 2,42, 1,88 et 0,84 °C avec les valeurs a priori.

Pour le faire rouler :

1. Télécharge et prépare les données en suivant `scripts/tasiapik_data/README.md`. Il faut accepter les conditions d'utilisation de Nordicana D et citer les jeux de données ; ils ne sont pas dans le dépôt.
2. `python scripts/06_calibrate.py` (quelques minutes) écrit `results/tasiapik_fit.npz` : le meilleur \( z \), sa covariance et l'a priori. Pour les ablations : `--tag=no_gw --prior=lam_gw:0.0001:0.01` (sans eau souterraine) et `--tag=no_inf --prior=f_inf:0.0005:0.01` (sans regel de l'eau de fonte).
3. `python scripts/07_tasiapik_outputs.py` calcule l'ensemble a posteriori, une rétrospective 1980-2024 et la carte « neige retenue × réchauffement », puis `python viz/tasiapik_export.py` en fait une page interactive (`viz/tasiapik.html`).

---

## Références

- *Dsouza et al. (2026). BoreaRL: A multi-objective RL environment for climate-adaptive boreal forest management. ICLR. https://arxiv.org/abs/2509.19846*
- *Dsouza et al. (2025). Assessing the climate benefits of afforestation in the Canadian Northern Boreal and Southern Arctic. Nature Communications. https://doi.org/10.1038/s41467-025-56699-9*
- *Stuenzi et al. (2021). Sensitivity of ecosystem-protected permafrost under changing boreal forest structures. Environmental Research Letters. https://doi.org/10.1088/1748-9326/ac153d*
- *Swaminathan & Voller (1992). A general enthalpy method for modeling solidification processes. Metallurgical Transactions B, 23, 651-664.*
- Sturm et al. (1997). The thermal conductivity of seasonal snow. Journal of Glaciology, 43(143), 26-41.
- # Lemieux et al. (2020). Subsurface ground temperature, Tasiapik Valley, Nunavik, Québec, v. 1.0 (2014-2019). Nordicana D70. https://doi.org/10.5885/45633XD-C5F505FAA5984669
- # CEN (2026). Climate station data from the Umiujaq region in Nunavik, Quebec, Canada. Nordicana D9. https://doi.org/10.5885/45120SL-067305A53E914AF0
- *Dagenais et al. (2020). Coupled cryo-hydrogeological modelling of permafrost dynamics near Umiujaq (Nunavik, Canada). Hydrogeology Journal, 28. https://doi.org/10.1007/s10040-020-02111-3*
- *Hersbach et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146, 1999-2049 (via l'API Open-Meteo).*
- *Cours IFT6162 : chapitres sur l'optimisation de trajectoire, iLQR/DDP et MPC, https://pierrelucbacon.com/rlbook/*

- Tian et al. (2026). NoahPy: a differentiable Noah land surface model for simulating permafrost thermo-hydrology. Geoscientific Model Development. https://gmd.copernicus.org/articles/19/57/2026/

- Li & Todorov (2004). Iterative linear quadratic regulator design for nonlinear biological movement systems. ICINCO.
- Tassa, Erez & Todorov (2012). Synthesis and stabilization of complex behaviors through online trajectory optimization. IROS.
- Nocedal & Wright (2006). Numerical Optimization, 2e éd., chapitre 17 (lagrangien augmenté). Springer.
- Rockafellar & Uryasev (2000). Optimization of conditional value-at-risk. Journal of Risk, 2(3), 21-41.
- Malo et al. (2021). Reinforcement learning in optimizing forest management. Canadian Journal of Forest Research, 51(10), 1393-1409.
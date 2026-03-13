<!--
Pandoc/LaTeX build metadata — ignored by GitHub renderer
title: "aXp — Arithmétique Multi-Précision Flottante par Expansion de Limbs IEEE-754"
subtitle: "Rapport Technique — Master AAC, ISIMA"
author: "Projet aXp" | date: "Mars 2026" | lang: fr
documentclass: report | geometry: margin=2.5cm | toc: true | toc-depth: 3
numbersections: true | colorlinks: true | linkcolor: blue | urlcolor: blue
header-includes: amsmath, amssymb, booktabs, graphicx, float, longtable
-->

# aXp — Arithmétique Multi-Précision Flottante par Expansion de Limbs IEEE-754

> **Rapport Technique** — Master AAC, ISIMA | Projet aXp | Mars 2026

## Table des Matières

1. [Pitch](#sec-pitch)
2. [Introduction](#sec-intro)
3. [Fondements Mathématiques](#sec-fondements)
4. [Architecture Logicielle](#sec-archi)
   - [Chaîne de Confiance](#sec-chaine-confiance)
5. [Algorithmes Arithmétiques](#sec-algo)
6. [Fonctions Transcendantes](#sec-transcendantes)
   - [Sub-Réduction et Double-Angle](#sec-sub-reduction)
7. [Validation et Précision](#sec-validation)
8. [Performances CPU](#sec-cpu)
   - [Speedup SIMD Arithmétique](#sec-simd-arith)
   - [Duel fp256 vs DDD (212 bits)](#sec-fp256-ddd)
   - [Performance des Transcendantes](#sec-perf-trans)
9. [Performances GPU (CUDA)](#sec-gpu)
   - [Résultats Compute-Bound](#sec-gpu-results)
   - [Transcendantes GPU](#sec-gpu-trans)
10. [Automate Pondéré d’Opérateurs](#sec-automate)
11. [Autocritique, Limites et Recommandations](#sec-autocritique)
12. [Rôle de l’Intelligence Artificielle](#sec-ia)
13. [Conclusion](#sec-conclusion)

---

- [Références](#sec-references)
- [Annexes](#sec-annexes)

---

# <a id="sec-pitch"></a>Pitch

L'arithmétique double-double (DD, 2 limbs `double`, ~106 bits de mantisse)
est l'approche classique pour dépasser la précision du `double` natif, mais
son recours exclusif aux ALU FP64 la pénalise sur les architectures GPU
modernes où les unités FP32 sont jusqu'à 64× plus nombreuses.  Ce rapport
étudie une alternative : **fp128**, une expansion de 4 limbs `float`
fournissant ~96 bits de mantisse dans le même budget mémoire (16 octets).
L'hypothèse est que le passage à FP32 compense la perte de 10 bits de
précision par un accès massif aux ALU FP32 sur GPU.

La bibliothèque **aXp** matérialise cette hypothèse dans un gabarit unique
`expansion<Policy>`, paramétré par une politique qui sélectionne le type de
limb et le backend (scalaire, SIMD AVX2, GPU CUDA) sans modifier le code
algorithmique.  DD, fp128, fp256 et leurs variantes vectorielles sont tous
des instanciations du même gabarit.

Les résultats confirment partiellement l'hypothèse :

1. **Précision** : fp128 atteint le plafond théorique de ~96 bits pour
   l'arithmétique et la majorité des fonctions transcendantes (sin, cos,
   sqrt, tan — moyenne 95.9–96.0 bits), validés contre un oracle MPFR à
   256 bits sur plus de 2,5 millions d'assertions de test.  Chaque type
   est mesuré contre sa propre référence MPFR (même entrée exacte).
   Le minimum absolu est de 34.6 bits pour exp aux extrêmes du domaine
   (absence de `expm1`), et de 88.3 bits pour log.

2. **CPU** : fp128 est 10.7× plus lent que DD en addition — un coût attendu,
   car 4 limbs `float` nécessitent plus d'EFT que 2 limbs `double`.  Les
   variantes SIMD (fp128v, 8 voies AVX2) apportent un gain significatif en
   arithmétique (2.2×–5.4×) grâce à une transposition AoS↔SoA optimisée
   par shuffles AVX2, et un gain comparable pour les transcendantes
   (1.8×–2.6×), ces dernières étant dominées par le calcul (Taylor/Newton).

3. **GPU** : sur RTX 4060 (Ada Lovelace, FP32:FP64 = 64:1), fp128 domine
   DD de **8.3× en addition** en régime compute-bound.  C'est le résultat
   central du projet.

4. **Cohérence** : les chemins fondation et optimisé produisent des résultats
   bit-identiques (0 mismatch sur 1 048 576 comparaisons CPU vs GPU).

Un automate pondéré à 4 nœuds et 16 transitions quantifie en outre l'effet
de l'enchaînement des opérations sur la précision : seul l'enchaînement
`div → div` entraîne une dégradation critique (37 bits perdus en moyenne).

---

# <a id="sec-intro"></a>Introduction

## Contexte et Motivation

La précision arithmétique native des processeurs — 24 bits pour `float`
(IEEE-754 binary32 [12, 17]) et 53 bits pour `double` (binary64) — est insuffisante
pour de nombreuses applications scientifiques et industrielles :

- **Géométrie computationnelle** : les prédicats géométriques (orientation,
  in-circle) exigent une arithmétique exacte pour éviter les décisions
  topologiques incorrectes [[4]](#ref-4).
- **Simulation physique** : les systèmes chaotiques (N-corps, dynamique des
  fluides) amplifient exponentiellement les erreurs d'arrondi.
- **Validation numérique** : comparer un algorithme approché à une référence
  haute-précision exige que la référence ait strictement plus de bits que
  le sujet testé.

Les solutions existantes — MPFR [[10]](#ref-10), Boost.Multiprecision [[11]](#ref-11) — fournissent
une précision arbitraire mais au prix d'allocations dynamiques, de branchements
et d'une incompatibilité avec les pipelines SIMD et GPU.

## Du Double-Double à l'Expansion 4-Limbs

L'approche par **expansion flottante** [[3]](#ref-3), [[4]](#ref-4), [[5]](#ref-5) représente un nombre
haute-précision comme la somme exacte de $N$ flottants matériels (les *limbs*),
sans chevauchement.  Le cas le plus simple et le plus répandu est le
**double-double** (DD) [[15]](#ref-15) : deux limbs `double` fournissant ~106 bits de
mantisse.  DD constitue le point de départ historique de ce travail — une
implémentation DD avait été développée antérieurement comme première
incursion dans l'arithmétique d'expansion, et sert dans ce projet de
**ligne de base** (*baseline*) contre laquelle toutes les performances sont
mesurées.

DD répond au besoin de précision étendue sur CPU, mais présente deux
limitations structurelles :

1. **Plafond de précision** : ~106 bits (2 × 53).  Pour des applications
   nécessitant ~96 bits, c'est suffisant, mais le type utilise 16 octets
   d'opérations FP64.
2. **Inefficacité sur GPU consumer** : les architectures GPU récentes (Ada
   Lovelace, Turing) consacrent jusqu'à 64× plus de silicium aux ALU FP32
   qu'aux ALU FP64.  DD, fondé sur `double`, ne peut exploiter cette
   asymétrie.

Ce constat pose la question centrale du projet :

> *Peut-on obtenir ~96 bits de mantisse en utilisant 4 limbs `float`
> au lieu de 2 limbs `double`, et cette approche est-elle plus performante
> sur les architectures où le ratio FP32:FP64 est fortement déséquilibré ?*

Le type **fp128** — `expansion<ScalarPolicy<float>>`, 4 limbs float, ~96
bits — est la réponse proposée.  Le présent rapport évalue cette hypothèse
en mesurant la précision, la performance CPU, la performance GPU, et la
stabilité des enchaînements d'opérations de fp128, systématiquement comparé
à DD comme ligne de base.

## Objectif Principal

L'objectif central du projet est de **démontrer la viabilité de fp128
(4×float, ~96 bits) sur GPU CUDA** comme alternative au double-double
sur les architectures où le ratio FP32:FP64 est fortement déséquilibré
(64:1 sur Ada Lovelace consumer).  Tout le reste — fp256, SIMD AVX2,
automate d'opérateurs, fonctions transcendantes — constitue des
**explorations complémentaires** qui éclairent le résultat principal
mais n'en sont pas la finalité.  Ces branches de travail ont été
poursuivies pour deux raisons : comprendre les limites de l'approche
par expansion au-delà du cas fp128/CUDA, et produire une bibliothèque
suffisamment complète pour être réutilisable.

## Objectifs Secondaires

Le cahier des charges fixe les objectifs suivants, tous subordonnés
à l'objectif principal :

1. **Généricité** : un gabarit `expansion<Policy>` paramétrable par le type
   de limb (`float`, `double`) et le backend (scalaire, SIMD, GPU).
2. **Double chemin arithmétique** : une implémentation de *fondation*
   (correctness-first, N-limbs générique) et une implémentation *optimisée*
   (spécialisée pour $N = 4$), bit-identiques après renormalisation.
3. **Fonctions transcendantes** : sqrt, exp, log, sin, cos, tan pour fp128
   et fp256, avec variantes SIMD-natives.
4. **Validation exhaustive** : oracle MPFR, tests de stress, validation
   croisée fondation vs optimisé, CPU vs GPU.
5. **Portabilité GPU** : compilation CUDA, exécution bit-identique au CPU.
6. **Déterminisme** : mêmes entrées → mêmes sorties, sur toute plateforme
   conforme IEEE-754.

## Organisation du Rapport

Le rapport est organisé comme un cheminement progressif de la théorie vers
l'expérience.  La [§3](#sec-fondements) pose les fondements mathématiques — la représentation
par expansion, les transformations exactes (EFT), la renormalisation — qui
rendent le concept de fp128 théoriquement viable.  La [§4](#sec-archi) montre comment
cette théorie se matérialise dans une architecture logicielle unifiée,
capable de produire DD, fp128, fp256 et leurs variantes SIMD à partir d'un
même gabarit `expansion<Policy>`.  La [§5](#sec-algo) entre dans le détail des
algorithmes arithmétiques (addition, multiplication, division), où l'on
maintient deux chemins — fondation et optimisé — pour garantir la
correction.  La [§6](#sec-transcendantes) étend le répertoire aux fonctions transcendantes,
confrontant l'architecture à l'épreuve de la réduction d'argument et
des approximations polynomiales.  La [§7](#sec-validation) valide la précision de
l'ensemble : oracle MPFR, validation croisée, tests de stress.

Vient ensuite la confrontation avec le matériel.  La [§8](#sec-cpu) mesure les
performances CPU (latence, throughput, speedup SIMD) et révèle un résultat
attendu : fp128 est plus lent que DD sur CPU, car 4 limbs impliquent plus
d'opérations que 2.  La [§9](#sec-gpu) transpose l'analyse au GPU et met en lumière
le résultat central : sur une architecture où FP32:FP64 = 64:1, fp128
domine DD de 8.3×.  La [§10](#sec-automate) s'interroge sur la stabilité des enchaînements
d'opérations via un automate pondéré.  La [§11](#sec-autocritique) effectue une autocritique,
identifie les limites et formule six recommandations pratiques.  La [§12](#sec-ia)
décrit le rôle de l'IA.  La [§13](#sec-conclusion) conclut.

---

# <a id="sec-fondements"></a>Fondements Mathématiques

Pour qu'une expansion 4×`float` puisse prétendre à ~96 bits de précision,
il faut que chaque opération arithmétique préserve un invariant structurel
rigoureux.  Cette section pose les trois piliers théoriques qui le garantissent :
la représentation par somme de limbs non-chevauchants, les transformations
exactes (EFT) qui capturent chaque erreur d'arrondi, et l'algorithme de
renormalisation qui rétablit les invariants après chaque opération.

## Représentation par Expansion Flottante Non-Chevauchante

Le type `expansion<Policy>` stocke une valeur $v$ comme une somme de
$N$ limbs IEEE-754 :

$$v = \sum_{i=0}^{N-1} l_i, \quad l_i \in \mathbb{F}_p$$

où $\mathbb{F}_p$ dénote l'ensemble des flottants IEEE-754 à $p$ bits de
mantisse ($p = 24$ pour `float`, $p = 53$ pour `double`).

### Invariants Fondamentaux

Pour que la représentation soit bien définie et exploitable, trois invariants
doivent être maintenus après chaque opération arithmétique :

**I1 — Ordre en magnitude :**
$$|l_0| \geq |l_1| \geq |l_2| \geq \cdots \geq |l_{N-1}|$$

**I2 — Non-chevauchement :**
$$|l_{i+1}| \leq \frac{1}{2}\,\mathrm{ulp}(l_i)$$

ce qui signifie qu'aucune paire de limbs consécutifs ne partage de bits
significatifs dans leur représentation binaire.

**I3 — Limb dominant normalisé :**
$$l_0 = \mathrm{fl}(v)$$

où $\mathrm{fl}(\cdot)$ dénote l'arrondi au plus proche pair.

Ces invariants garantissent que la somme des limbs est exacte en précision
infinie, et que la troncature au-delà de $N$ limbs est l'erreur d'arrondi
minimale [3, 6].

### Précision Théorique

Pour fp128 ($N = 4$, limbs `float`, $p = 24$) :

$$\text{Précision} \approx N \times p = 4 \times 24 = 96 \text{ bits de mantisse}$$

La précision effective peut être légèrement inférieure en raison du
chevauchement résiduel entre limbs après renormalisation, et significativement
réduite lors d'une annulation catastrophique (soustraction de valeurs
proches en magnitude).

Pour fp256 ($N = 4$, limbs `double`, $p = 53$) :

$$\text{Précision} \approx 4 \times 53 = 212 \text{ bits de mantisse}$$

## Transformations Exactes (EFT)

Les Transformations Exactes (*Error-Free Transformations*) [[18]](#ref-18) sont les briques
de base de l'arithmétique d'expansion.  Chaque EFT calcule un résultat et
un terme d'erreur dont la somme est **exactement** égale au résultat mathématique,
sans aucune erreur d'arrondi.

### TwoSum (Knuth, 1969 ; Møller, 1965)

Pour $a, b \in \mathbb{F}_p$, TwoSum calcule $(s, e)$ tels que :

$$a + b = s + e \quad \text{(exactement)}$$

**sans précondition** sur les magnitudes relatives.

```
s  =  a + b
v  =  s - a
e  =  (a - (s - v)) + (b - v)
```

**Coût** : 6 opérations flottantes.  **Références** : Knuth [[2]](#ref-2), Møller (1965).

**Preuve d'exactitude** (d'après Knuth [[2]](#ref-2), Dekker [[1]](#ref-1)).

Soient $a, b \in \mathbb{F}_p$ et $s = \mathrm{fl}(a + b)$.  Posons
$\delta = (a + b) - s$ l'erreur d'arrondi.  L'objectif est de montrer
que $e = \delta$.

*Étape 1.* Par le théorème de Dekker [[1]](#ref-1), lorsque $s = \mathrm{fl}(a + b)$,
le calcul $v = \mathrm{fl}(s - a)$ satisfait la propriété suivante :
les termes $s - v$ et $b - v$ sont tous deux **exactement représentables**
dans $\mathbb{F}_p$ (sans erreur d'arrondi).

*Étape 2.* Par construction :
$$a - (s - v) + (b - v) = a + b - s = \delta$$

Comme $|a - (s - v)|$ et $|b - v|$ sont chacun bornés par
$\tfrac{1}{2}\,\mathrm{ulp}(s)$ et ne partagent pas de bits significatifs
(ils résident dans des plages d'exposants disjointes), leur somme est
aussi exacte dans $\mathbb{F}_p$.

*Conclusion.* $e = (a - (s - v)) + (b - v) = \delta$, donc
$s + e = a + b$ exactement.  $\square$

### FastTwoSum (Dekker, 1971)

Même propriété que TwoSum mais avec une **précondition** : $|a| \geq |b|$.

```
s  =  a + b
e  =  b - (s - a)
```

**Coût** : 3 opérations flottantes [[1]](#ref-1).  Deux fois plus rapide que TwoSum.

**Avertissement** : violer la précondition $|a| \geq |b|$ produit
silencieusement des résultats incorrects — aucune exception, aucun avertissement.
C'est une source de bugs insidieuse dans tout code fondé sur les EFT.

### TwoProd (Dekker, 1971 [[1]](#ref-1) ; variante FMA [[22]](#ref-22))

Pour $a, b \in \mathbb{F}_p$, TwoProd calcule $(p, e)$ tels que :

$$a \times b = p + e \quad \text{(exactement)}$$

**Avec FMA matériel** (2 opérations) :
```
p  =  a * b
e  =  fma(a, b, -p)
```

**Sans FMA** — méthode par décomposition Split (17 opérations) :

L'opération Split décompose un flottant $a$ en deux parties non-chevauchantes
$a_{\text{hi}}$ et $a_{\text{lo}}$ ayant chacune au plus $\lceil p/2 \rceil$
bits significatifs, via le facteur de split $\sigma = 2^{\lceil p/2 \rceil} + 1$ :

$$a = a_{\text{hi}} + a_{\text{lo}}, \quad t = \sigma \cdot a, \quad
a_{\text{hi}} = t - (t - a), \quad a_{\text{lo}} = a - a_{\text{hi}}$$

Pour `float` ($p = 24$) : $\sigma = 2^{12} + 1 = 4097$.
Pour `double` ($p = 53$) : $\sigma = 2^{27} + 1 = 134\,217\,729$.

Le produit exact est ensuite reconstruit par quatre multiplications
partielles [1, 7].

### Détection et Gestion du FMA

| Plateforme | Détection | Intrinsèque |
|:-----------|:----------|:------------|
| CPU (GCC/Clang) | `#ifdef __FMA__` | `std::fma()` |
| GPU (CUDA) | Toujours disponible | `__fmaf_rn()` (float), `__fma_rn()` (double) |

**Invariant de compilation** : le compilateur ne doit **jamais** fusionner
automatiquement
$a \times b + c$ en FMA non contrôlé, car cela modifie l'arrondi et
invalide les preuves d'exactitude des EFT.  Le drapeau `-ffp-contract=off`
(GCC/Clang) interdit cette fusion.  Seul `TwoProd` invoque FMA
explicitement via `std::fma()`.

Une référence complète sur l'arithmétique flottante est l'ouvrage de
Muller et al. [[8]](#ref-8), qui couvre exhaustivement les EFT, les expansions, et
les fonctions élémentaires.  La sommation compensée est un cas particulier
de l'arithmétique d'expansion [[9]](#ref-9), et les bornes d'erreur des briques
double-word sont formalisées dans [[7]](#ref-7).

## Renormalisation

Après chaque opération arithmétique, les limbs résultants peuvent violer
les invariants I1–I3.  La **renormalisation** les restaure.

L'algorithme utilisé est celui de **Hida, Li et Bailey** [5, 6], en deux passes :

**Passe 1 — Bottom-up (TwoSum)** :

Pour $i = N-1$ jusqu'à $1$ : $(l_{i-1}, l_i) \leftarrow \text{TwoSum}(l_{i-1}, l_i)$

Cette passe propage les reports (*carries*) vers le limb le plus significatif.
Après cette passe, $|l_0| \geq |l_1| \geq \ldots$, ce qui rend FastTwoSum
licite pour la passe suivante.

**Passe 2 — Top-down (FastTwoSum)** :

Pour $i = 0$ jusqu'à $N-2$ : $(l_i, l_{i+1}) \leftarrow \text{FastTwoSum}(l_i, l_{i+1})$

Cette passe pousse les erreurs résiduelles vers les limbs les moins
significatifs, rétablissant la propriété de non-chevauchement.

Pour fp128 ($N = 4$), la renormalisation effectue 3 `TwoSum` + 3 `FastTwoSum`
= **27 opérations flottantes**.

---

# <a id="sec-archi"></a>Architecture Logicielle

Les fondements mathématiques de la section précédente — représentation par
expansion, EFT, renormalisation — sont indépendants du type de limb.  Rien
n'empêche de les instancier avec `float` (fp128) aussi bien qu'avec `double`
(DD, fp256).  La question devient alors : comment concevoir un code unique
capable de produire tous ces types, scalaires ou vectoriels, CPU ou GPU,
sans duplication ?

La réponse est un unique gabarit de classe `expansion<Policy>`, paramétré
par une politique qui sélectionne le type de limb et le backend.  Cette
section détaille ce gabarit, le Policy Pattern qui le rend extensible,
les types concrets qu'il engendre, le layout mémoire SIMD, et la
chaîne de confiance qui garantit la correction à chaque niveau.

## Le Gabarit `expansion<Policy>`

La décision architecturale fondamentale est de n'avoir **qu'un seul** gabarit
de classe pour tous les types multi-précision :

```cpp
namespace aXp {

template<typename Policy>
class expansion {
public:
    using element_type = typename Policy::element_type;
    static constexpr std::size_t N = Policy::limb_count;     // 4
    static constexpr std::size_t W = Policy::simd_width;     // 1 ou 8 ou 4

    std::array<element_type, N> limb{};

    void renormalize() noexcept;

    friend auto operator+(const expansion& a, const expansion& b)
        -> expansion;
    // ... -, *, /
};

using fp128  = expansion<ScalarPolicy<float>>;    // 4×float,  ~96 bits
using fp256  = expansion<ScalarPolicy<double>>;   // 4×double, ~212 bits
using fp128v = expansion<SimdFloatPolicy>;         // 8-wide AVX2
using fp256v = expansion<SimdDoublePolicy>;        // 4-wide AVX2

} // namespace aXp
```

Ce choix élimine trois anti-patterns courants dans les bibliothèques
multi-précision : les hiérarchies de types parallèles, les politiques
définies mais jamais utilisées comme paramètre de gabarit, et la
duplication du code opérateur dans des types distincts.

## Le Policy Pattern

Le Policy Pattern est le mécanisme de sélection du backend.  Chaque politique
fournit le contrat suivant :

| Composant | Description |
|:----------|:------------|
| `element_type` | Type des limbs (`float`, `double`, `native_simd<float>`, ...) |
| `scalar_type` | Type scalaire sous-jacent (`float` ou `double`) |
| `limb_count` | Nombre de limbs par expansion (toujours 4 dans cette implémentation) |
| `simd_width` | Nombre de valeurs traitées en parallèle (1 pour scalaire, 8 pour AVX2 float, 4 pour AVX2 double) |
| `TwoSum(a, b)` | Addition exacte → $(s, e)$ |
| `FastTwoSum(a, b)` | Addition exacte conditionnelle → $(s, e)$ |
| `TwoProd(a, b)` | Multiplication exacte → $(p, e)$ |
| `is_finite(x)` | Test de finitude |
| `zero()` | Élément neutre de l'addition |

### Politiques Implémentées

| Politique | Backend | Largeur SIMD | Compatible GPU |
|:----------|:--------|:-------------|:---------------|
| `ScalarPolicy<float>` | EFT scalaires (eft.hpp) | 1 | Oui (CUDA) |
| `ScalarPolicy<double>` | EFT scalaires (eft.hpp) | 1 | Oui (CUDA) |
| `SimdFloatPolicy` | EFT SIMD (simd\_eft.hpp) | 8 (AVX2) | Non |
| `SimdDoublePolicy` | EFT SIMD (simd\_eft\_double.hpp) | 4 (AVX2) | Non |

L'avantage architectural : un seul code `add4<Policy>(...)` sert les quatre
politiques.  L'instanciation du gabarit sur `SimdFloatPolicy` génère
automatiquement du code AVX2 vectorisé sans aucune duplication.

## Inventaire des Types : Généalogie et Rôle

Le gabarit `expansion<Policy>` engendre une famille de types.  Chacun
existe pour une raison précise dans l'évaluation comparative ; la table
ci-dessous est suivie d'une explication de leur rôle respectif.

| Type | Limbs | Stockage | Bits mantisse | ALU | SIMD | GPU |
|:-----|:------|:---------|:--------------|:----|:-----|:----|
| `float` | 1 | 4 B | 24 | FP32 | — | oui |
| `double` | 1 | 8 B | 53 | FP64 | — | oui |
| DD | 2×`double` | 16 B | ~106 | FP64 | — | oui |
| **fp128** | **4×`float`** | **16 B** | **~96** | **FP32** | — | **oui** |
| fp128v | 4×`floatv` | 128 B | ~96 ×8 | FP32 | AVX2 ×8 | — |
| fp256 | 4×`double` | 32 B | ~212 | FP64 | — | — |
| fp256v | 4×`doublev` | 128 B | ~212 ×4 | FP64 | AVX2 ×4 | — |
| DDD | 2×DD | 32 B | ~212 | FP64 | — | — |

**Rôle de chaque type dans le projet :**

- **`float`, `double`** — Types natifs IEEE-754.  Servent de plancher de
  comparaison (aucune expansion).
- **DD (Double-Double)** — L'antécédent direct de fp128 : deux limbs
  `double` fournissant ~106 bits de mantisse.  DD avait été implémenté
  antérieurement comme première étape vers l'arithmétique d'expansion, et
  constitue dans ce projet la **ligne de base** historique.  Toutes les
  comparaisons de performance (CPU [§8](#sec-cpu), GPU [§9](#sec-gpu)) sont rapportées à DD.
- **fp128** — Le sujet central du rapport.  Quatre limbs `float` dans le
  même budget mémoire (16 B) que DD, avec ~96 bits de mantisse.
  L'hypothèse est que le passage à FP32 compense la perte de 10 bits de
  précision par un accès aux ALU FP32, 64× plus nombreuses sur GPU
  consumer.
- **fp128v** — La variante SIMD de fp128 : 8 valeurs fp128 traitées en
  parallèle par AVX2 (layout SoA).  Elle quantifie le gain obtenu par
  vectorisation sur CPU.
- **fp256** — L'extension naturelle de fp128 au type `double` : quatre
  limbs `double` fournissant ~212 bits.  Elle vérifie que l'architecture
  unifiée s'adapte à un autre point de la courbe précision/performance.
- **fp256v** — La variante SIMD de fp256 (4-wide AVX2 double).
- **DDD (Triple-Double)** — Construction naïve : deux blocs DD empilés
  récursivement.  Inclus uniquement comme **concurrent direct** de fp256
  pour montrer que l'expansion 4-limbs native est plus efficace qu'une
  composition récursive de paires.

## Layout SoA pour SIMD

Le type fp128v utilise un layout **Structure-of-Arrays** (SoA) :

```
fp128v = { floatv l0, floatv l1, floatv l2, floatv l3 }
  où floatv = native_simd<float> = __m256 sur AVX2 (8 lanes)
```

Ce choix est critique pour la performance SIMD : chaque opération EFT
(TwoSum, TwoProd) s'applique simultanément à 8 valeurs fp128 sans
nécessiter de scatter/gather.

**Alternative rejetée** : le layout AoS (*Array-of-Structures*)
`native_simd<fp128>` n'est pas compatible avec `std::experimental::simd`
et aurait nécessité des shuffles inter-registres coûteux.

**Transposition AoS↔SoA** : les données utilisateur sont stockées en
layout AoS (chaque fp128 = 4 floats contigus).  Les routines `load()`
et `store()` effectuent une transposition matricielle 8×4 ↔ 4×8 via
des shuffles SSE/AVX2 (`_mm_unpacklo/hi_ps`, `_mm_movelh/hl_ps`,
`_mm256_insertf128_ps`), évitant le coût prohibitif d'un scatter/gather
scalaire (cf. [§8.3](#sec-simd-arith)).

## <a id="sec-chaine-confiance"></a>Chaîne de Confiance

La chaîne de validation s'organise en niveaux de confiance :

$$\text{MPFR} \xrightarrow{\text{valide}} \text{Fondation}
 \xrightarrow{\text{bit-identique}} \text{Optimisé}
 \xrightarrow{\text{bit-identique}} \text{SIMD / GPU}$$

- **MPFR** (oracle externe, 256 bits) valide le chemin fondation.
- Le chemin fondation (algorithme générique N-limbs) est la *source de vérité*
  interne.
- Le chemin optimisé (spécialisé 4-limbs) doit produire le même tableau de
  limbs que le fondation pour toute entrée.
- Le portage SIMD et GPU doit être bit-identique au scalaire.

---

# <a id="sec-algo"></a>Algorithmes Arithmétiques

L'architecture unifiée fournit le cadre ; il reste à le remplir avec des
algorithmes qui préservent ~96 bits de précision à chaque calcul.  Les
quatre opérations fondamentales (addition, soustraction, multiplication,
division) sont implémentées dans deux chemins parallèles : **fondation**
(générique, correction d'abord) et **optimisé** (spécialisé $N = 4$,
performance d'abord).  Le contrat est strict : les deux chemins doivent
produire des résultats **bit-identiques** après renormalisation, ce qui
permet de valider l'un par l'autre.

## Addition

### Chemin Fondation

L'addition fondation fusionne les $2N$ limbs des deux opérandes dans un
buffer de travail, les trie par magnitude décroissante (tri par insertion,
$M = 2N$ petit), puis accumule par cascade TwoSum (*grow-expansion*,
d'après Shewchuk [[4]](#ref-4)) :

**Algorithme — Addition fondation (fusion + grow-expansion TwoSum)**

> **Entrée** : expansions $a = (a_0, \ldots, a_{N-1})$, $b = (b_0, \ldots, b_{N-1})$
> **Sortie** : expansion $r = (r_0, \ldots, r_{N-1})$ telle que $r \approx a + b$
>
> 1. $\text{work} \leftarrow [a_0, \ldots, a_{N-1},\; b_0, \ldots, b_{N-1}]$
> 2. Trier work par $|\cdot|$ décroissant
> 3. $r_0 \leftarrow \text{work}[0]$
> 4. **Pour** $k = 1$ **à** $2N - 1$ :
>    - $\text{carry} \leftarrow \text{work}[k]$
>    - **Pour** $i = 0$ **à** $N - 1$ :
>      - $(r_i,\; \text{carry}) \leftarrow \text{TwoSum}(r_i,\; \text{carry})$
> 5. Renormalize $(r_0, \ldots, r_{N-1})$
> 6. **Retourner** $r$

### Chemin Optimisé (fp128, $N = 4$)

L'addition optimisée, dérivée de l'algorithme QD de Hida-Li-Bailey [5, 6],
effectue des TwoSum par paires de limbs correspondants avec propagation
en cascade de l'erreur, puis renormalise.  Coût : ~30 opérations flottantes,
contre ~50 pour le fondation.

```
(s0, e0)  =  TwoSum(a0, b0)
(s1, e1)  =  TwoSum(a1, b1)     (s1', e1')  =  TwoSum(s1, e0)
(s2, e2)  =  TwoSum(a2, b2)     (s2', e2')  =  TwoSum(s2, e1'+e1)
(s3, _)   =  TwoSum(a3, b3)     s3'  =  s3 + e2' + e2
renorm4(s0, s1', s2', s3')
```

## Soustraction

La soustraction est obtenue par complément de l'opérande droit :
$a - b = a + (-b)$.  L'inversion de signe se fait par négation de chaque
limb : $(-b)_i = -b_i$, ce qui préserve tous les invariants I1–I3.
L'addition est ensuite invoquée normalement.  La soustraction a donc le
même coût et les mêmes propriétés de précision que l'addition.

## Multiplication

### Chemin Fondation

La multiplication fondation effectue une convolution complète $N \times N$
via TwoProd, générant $2N^2$ termes intermédiaires.  Ces termes sont triés
par magnitude et accumulés par cascade TwoSum.  Seuls les $N$ limbs les plus
significatifs sont retenus.

### Chemin Optimisé (fp128, $N = 4$)

L'algorithme optimisé de Hida-Li-Bailey organise les produits partiels en
4 niveaux selon la somme des indices :

| Niveau | Produits partiels | Poids relatif |
|:-------|:------------------|:--------------|
| 0 | $a_0 b_0$ | $O(1)$ |
| 1 | $a_0 b_1, a_1 b_0$ | $O(\epsilon)$ |
| 2 | $a_0 b_2, a_1 b_1, a_2 b_0$ | $O(\epsilon^2)$ |
| 3 | $a_0 b_3, a_1 b_2, a_2 b_1, a_3 b_0$ | $O(\epsilon^3)$ |

Les produits de niveau $\geq 4$ (e.g., $a_2 b_3$) contribuent $O(\epsilon^4)$
et sont tronqués.  Les niveaux 0–2 utilisent `TwoProd` exact ; le niveau 3
utilise une multiplication scalaire simple (l'erreur étant dans le bruit de
la troncature).

**Coût total** : ~193 opérations flottantes, dont 6 `TwoProd`
(exactes via FMA) et 8 `TwoSum` pour l'accumulation inter-niveaux,
plus 4 multiplications scalaires et ~12 additions au niveau 3 [5, 7].

## Division

### Chemin Fondation

La division fondation utilise une **division longue itérative** :

**Algorithme — Division fondation (division longue)**

> **Entrée** : expansions $a$, $b$ ($b \neq 0$)
> **Sortie** : expansion $q$ telle que $q \approx a / b$
>
> 1. $r \leftarrow a$
> 2. **Pour** $i = 0$ **à** $N - 1$ :
>    - $q_i \leftarrow r_0 \;/\; b_0$
>    - $r \leftarrow r - q_i \cdot b$
> 3. Renormalize $(q_0, \ldots, q_{N-1})$
> 4. **Retourner** $q$

### Chemin Optimisé — Division Longue avec `scalar_mul4`

Le chemin optimisé utilise la même structure de division longue que le
chemin fondation, mais avec l'opération `scalar_mul4` (scalaire × expansion)
au lieu de la multiplication complète `mul4` :

**Algorithme — Division optimisée (division longue, Hida-Li-Bailey [[5]](#ref-5))**

> **Entrée** : expansions $a$, $b$ ($b_0 \neq 0$)
> **Sortie** : expansion $q$ telle que $q \approx a / b$
>
> 1. $r \leftarrow a$
> 2. **Pour** $i = 0$ **à** $3$ :
>    - $q_i \leftarrow r_0 \;/\; b_0$
>    - $r \leftarrow r - \texttt{scalar\_mul4}(q_i,\; b)$
> 3. Renormalize $(q_0, q_1, q_2, q_3)$
> 4. **Retourner** $q$

Chaque itération produit un chiffre $q_i$ de précision float (~24 bits) ;
après 4 itérations, le quotient accumule $4 \times 24 = 96$ bits.  La
convergence est **linéaire** en le nombre d'itérations (chaque itération
ajoute ~$p$ bits).

**Coût total** : $4 \times (1\text{ div} + \texttt{scalar\_mul4} +
\texttt{sub4}) + \texttt{renorm4} \approx 680$ opérations flottantes,
dominé par les 4 appels à `scalar_mul4` (~100 flops chacun).

## Garde d'Entrée et Fallback

Le chemin optimisé inclut une garde légère `needs_fallback(a, b)` qui
teste si un limb est non-fini (NaN, $\pm\infty$).  Quand la garde
déclenche, l'opération délègue au chemin fondation, garantissant que la
correction n'est jamais compromise par les hypothèses du chemin optimisé.

## Décompte Formel des Opérations Flottantes

Le tableau suivant récapitule le coût exact de chaque opération pour le
chemin optimisé ($N = 4$), décomposé par type de brique EFT.  Le coût de
chaque brique est : TwoSum = 6 flops, FastTwoSum = 3 flops, TwoProd = 2
flops (avec FMA matériel) ou 17 flops (sans FMA).  La renormalisation
Hida-Li-Bailey (3 TwoSum + 3 FastTwoSum = 27 flops) est incluse dans le total.

| Opération | TwoSum | FastTwoSum | TwoProd | add/sub simples | Renorm | **Total** |
|:----------|-------:|-----------:|--------:|----------------:|-------:|----------:|
| Addition | 4 (24) | — | — | 4 (4) | 27 | **~55** |
| Soustraction | 4 (24) | — | — | 4+4 (8) | 27 | **~59** |
| Multiplication | 8 (48) | — | 6 (12) | 16 (16) | 27 | **~103** |
| Division (4 iter.) | 4×3 (72) | 4×3 (36) | 4×4 (32) | 4×4 (16) | 4×27+27 (135) | **~291** |

*Format : nombre d'appels (coût en flops). Les totaux incluent la renormalisation
finale.  Les coûts TwoProd supposent la disponibilité du FMA matériel.
Les estimations de ~193 flops (multiplication) et ~680 flops (division)
citées précédemment correspondent à des décomptes dans la littérature [[5]](#ref-5) incluant
des opérations auxiliaires (branchements, tests de garde, copies) non comptabilisées
ci-dessus comme opérations flottantes pures.*

---

# <a id="sec-transcendantes"></a>Fonctions Transcendantes

L'arithmétique de base — add, sub, mul, div — suffit pour beaucoup
d'applications (géométrie computationnelle, sommations compensées).  Mais
dès qu'un utilisateur écrit `sin(x)` ou `exp(x)`, le bibliothèque doit
fournir des transcendantes ayant la même qualité de précision.
Cette extension impose un défi supplémentaire : la **réduction d'argument**,
où la précision des constantes mathématiques ($\pi/2$, $\ln 2$) devient le
facteur limitant principal.

## Stratégie Générale

Toutes les fonctions transcendantes suivent le schéma classique en trois
phases :

1. **Réduction d'argument** : ramener $x$ dans un petit intervalle $[a, b]$
   où la convergence est rapide.
2. **Approximation polynomiale** : série de Taylor tronquée sur l'intervalle
   réduit.
3. **Reconstruction** : identités trigonométriques ou exponentielles pour
   remonter au domaine original.

## Réduction d'Argument Cody-Waite

### Le Problème de la Cancellation

Pour sin et cos, la réduction $x \mapsto x - j \cdot \frac{\pi}{2}$ perd
de la précision si la constante $\frac{\pi}{2}$ n'est pas représentée avec
suffisamment de bits.  L'approche naïve (`x - j * M_PI_2`) génère une erreur de
cancellation catastrophique quand $x$ est un multiple quasi-exact de
$\frac{\pi}{2}$.

### Approche Cody-Waite Multi-Composante

La technique de Cody et Waite [[CW80]](#ref-CW80) décompose la constante en plusieurs
composantes dont la somme est exacte :

$$\frac{\pi}{2} \approx D_1 + D_2 + D_3 \quad \text{(triple-double, ~96 bits)}$$
$$\frac{\pi}{2} \approx D_1 + D_2 + D_3 + D_4 + D_5 \quad \text{(quintuple-double, ~265 bits)}$$

La soustraction $x - j \cdot (D_1 + D_2 + D_3)$ est effectuée composante
par composante, chaque soustraction partielle étant exacte par TwoProd.

### Comparaison des Stratégies de Réduction

Deux stratégies de réduction de l'argument trigonométrique ont été
retenues et mesurées :

| Stratégie | Bits de $\pi/2$ | Domaine valide | Min bits (sin) | Coût |
|:----------|:---------------|:---------------|:--------------|:-----|
| Standard CW (triple-double) | ~96 | $|x| \leq 2^{24}$ | 86.6 | 1.00× |
| **Extended CW (quintuple-double)** | **~265** | $|x| \leq 2^{100}$ | **92.5** | **1.05×** |

**Résultat** : Extended CW relève le plancher de précision de 6 bits
(86.6 → 92.5) pour un surcoût de seulement 5 %.

> **Note historique** : une réduction de Payne-Hanek (896 bits de $2/\pi$,
> domaine illimité) a été explorée en phase de développement [[14]](#ref-14).
> Contre-intuitivement, elle dégradait la précision minimale (~85 bits)
> car la reconstruction par décomposition de Dekker accumulait plus
> d'erreurs d'arrondi que la soustraction directe CW.  L'implémentation
> a été retirée au profit d'Extended CW.

## <a id="sec-sub-reduction"></a>Sub-Réduction et Double-Angle

L'évaluation directe de $\sin(r)$ par la série de Taylor [[21]](#ref-21) sur
$r \in [-\pi/4,\; \pi/4]$ nécessite de nombreux termes car $|r|$
peut atteindre ${\sim}\,0{,}785$, ce qui ralentit la convergence.
La technique de **sub-réduction** divise l'argument par $2^K$ pour
obtenir un argument beaucoup plus petit, évalue la série avec moins
de termes, puis reconstruit le résultat par $K$ applications de la
formule de double-angle.

L'algorithme comporte quatre étapes.

### Étape 1 — Sous-réduction

$$t = \frac{r}{2^K}$$

Pour fp128, $K = 4$ donne $|t| \leq \dfrac{\pi/4}{16} \approx 0{,}049$.
Pour fp256, $K = 5$ donne $|t| \leq \dfrac{\pi/4}{32} \approx 0{,}025$.

### Étape 2 — Série de Taylor (sinus uniquement)

Seul $\sin(t)$ est calculé par la série de Taylor :

$$\sin(t) = \sum_{k=0}^{N} \frac{(-1)^{k}\, t^{\,2k+1}}{(2k+1)!}
         = t - \frac{t^{3}}{3!} + \frac{t^{5}}{5!} - \frac{t^{7}}{7!}
           + \cdots$$

évaluée par la récurrence :

$$\mathrm{term}_{k} = \mathrm{term}_{k-1} \times \frac{-t^{2}}{2k\,(2k+1)}$$

Comme $|t|$ est très petit, la convergence est rapide : pour fp128
($K = 4$), 7 itérations de la boucle suffisent (degré maximal
$t^{15}$, erreur de troncature $t^{17}/17! < 2^{-107}$) au lieu
des 12 itérations nécessaires sans sous-réduction.

### Étape 3 — Cosinus par racine carrée

Le cosinus n'est **pas** évalué par sa propre série de Taylor.
Puisque $|t|$ est petit ($\sin^{2}(t) \approx 0{,}002$ pour $K = 4$),
la formule suivante est numériquement stable (pas de cancellation) :

$$\cos(t) = \sqrt{1 - \sin^{2}(t)}$$

Cela économise une chaîne de multiplications et fournit $\cos(t)$
avec la précision pleine de $\sqrt{\,}$ (Newton-Héron).

### Étape 4 — Reconstruction par double-angle

Les valeurs $\sin(r)$ et $\cos(r)$ sont reconstruites par $K$
itérations successives :

$$\sin(2\theta) = 2\,\sin\theta\,\cos\theta$$

$$\cos(2\theta) = \sqrt{1 - \sin^{2}(2\theta)}$$

La formule algébrique $\cos(2\theta) = 2\cos^{2}\theta - 1$ est
délibérément évitée car elle accumule des erreurs d'arrondi sur
$K$ itérations.  Le passage par $\sqrt{\,}$ re-normalise
le cosinus à chaque pas, maintenant la précision pleine.

### Résumé

| Type | $K$ | Itérations Taylor | Degré max | $|t|_{\max}$ | Reconstruction |
|:-----|:----|:-----------------|:----------|:-------------|:---------------|
| fp128 | 4 | 7 | $t^{15}$ | $\approx 0{,}049$ | 4× double-angle |
| fp256 | 5 | 13 | $t^{27}$ | $\approx 0{,}025$ | 5× double-angle |

## Racine Carrée — Newton-Héron

L'algorithme de Newton-Héron [[20]](#ref-20) pour $\sqrt{a}$ itère :

$$x_{n+1} = \frac{1}{2}\left(x_n + \frac{a}{x_n}\right)$$

La convergence est **quadratique** : à partir d'une graine `double`
($\approx 53$ bits), une itération donne ~106 bits (≥ 96 bits de fp128),
deux itérations donnent ~212 bits (≥ 212 bits de fp256).

**Performance** : sqrt affiche la latence la plus faible des six
transcendantes (245 ns fp128), bénéficiant du speedup SIMD maximal
parmi les transcendantes (2.6× sur 8 lanes) grâce à l'absence de
branchement conditionnel.

## Exponentielle et Logarithme

### exp($x$)

Réduction : $x = k \ln 2 + r$ avec $k = \lfloor x / \ln 2 \rceil$,
$|r| \leq \frac{\ln 2}{2}$.

Approximation : série de Taylor $e^r \approx 1 + r + \frac{r^2}{2!} +
\ldots + \frac{r^7}{7!}$ (fp128, 7 termes).

Reconstruction : $e^x = 2^k \cdot e^r$ via `ldexp`.

**Cas limite** : pour $|x| \approx 80$ (float), $k \approx 115$, et l'erreur
de $\ln 2$ est amplifiée par $k$, ce qui explique le minimum de 34.6 bits
pour fp128.  L'implémentation de `expm1` relèverait ce plancher.

### log($x$)

Itération de Newton sur l'exponentielle :

$$y_{n+1} = y_n + x \cdot e^{-y_n} - 1$$

Chaque itération nécessite un calcul complet de `exp` en fp128, induisant
une latence de 2992 ns (11.7× celle de sqrt).

## Tangente

Implémentée comme $\tan(x) = \sin(x) / \cos(x)$, avec sin et cos calculés
simultanément à partir de la même réduction Cody-Waite.  Coût : environ
2× celui de sin (8860 ns fp128).

## Variantes SIMD-Natives

Une approche naïve consisterait à appliquer chaque transcendante
élément par élément (extract → calcul scalaire → insert).  Cette
stratégie annule le parallélisme SIMD et n'offre aucun speedup.

L'implémentation retenue utilise une **architecture hybride** :

| Phase | Backend | Raison |
|:------|:--------|:-------|
| Réduction d'argument (Cody-Waite) | Scalaire per-lane | Le quotient entier $j$ diffère entre les lanes |
| Cœur Taylor / Newton / squarings | **SIMD** | Même polynôme évalué sur toutes les lanes |
| Reconstruction double-angle | **SIMD** | Identités appliquées uniformément |
| Cas spéciaux (NaN, inf, zéro) | Scalaire | Fallback per-lane |

**Helpers SIMD dédiés** : `renormalize_v`, `div_small_v`, `ldexp_v`,
`ldexp_per_lane`, `sqrt_positive_v`, `sincos_reduced_v`.

---

# <a id="sec-validation"></a>Validation et Précision

Les sections précédentes ont construit l'édifice — théorie, architecture,
algorithmes, transcendantes.  Avant de s'intéresser à la performance, il
faut répondre à une question préalable : **les résultats sont-ils corrects ?**
Cette section présente la méthodologie de validation par oracle MPFR et les
résultats de précision obtenus, pour les quatre opérations arithmétiques
et les six fonctions transcendantes, sur fp128 et fp256.

## Méthodologie de Mesure

### Oracle MPFR

Toutes les mesures de précision utilisent la bibliothèque GNU MPFR [[10]](#ref-10)
comme oracle :

- Précision de travail : **256 bits** (pour l'arithmétique et les
  transcendantes standards), **384 bits** (pour l'automate d'opérateurs).
- Les opérations MPFR (`mpfr_add`, `mpfr_sin`, etc.) servent de référence
  exacte.

### Métrique : Bits Corrects

$$\text{bits corrects} = -\log_2\left(\left|\frac{v_{\text{type}} -
  v_{\text{MPFR}}}{v_{\text{MPFR}}}\right|\right)$$

Cette métrique mesure le nombre de bits significatifs en accord entre le
résultat du type testé et l'oracle MPFR.  Un résultat parfait (erreur nulle)
donne +∞ ; un résultat sans aucun bit correct donne 0.

> **Point critique** : la valeur MPFR de référence $v_{\text{MPFR}}$ doit
> être calculée à partir de la **même entrée exacte** que celle vue par le
> type testé.  Comparer `sin(float_x)` à `MPFR sin(double_x)` (où
> `float_x ≠ double_x` en général) mesure le mélange erreur algorithmique
> + erreur d'arrondi de l'entrée, produisant des valeurs artificiellement
> élevées ou basses.  Les résultats ci-dessous utilisent
> tous $v_{\text{MPFR}} = f(\text{to\_mpfr}(x_{\text{type}}))$.

### Protocole Expérimental

- **Échantillons** : 100 000 par fonction × 4 types (float, double, fp128, fp256).
- **Référence MPFR** : chaque type est comparé à sa **propre référence MPFR**,
  calculée à partir de l'entrée exacte que le type voit.  Par exemple,
  `sin(float_x)` est comparé à `MPFR sin(float_x)` (et non `MPFR sin(double_x)`).
  Ceci élimine l'artefact où la différence d'entrée masque la vraie erreur
  algorithmique.
- **Plafonnement** : les bits corrects sont plafonnés au maximum théorique
  du type (float = 24, double = 53, fp128 = 96, fp256 = 212).
- **Distributions** :
  - Trigonométriques : $\mathcal{U}(-20, 20)$ (sin, cos), $\mathcal{U}(-1.5, 1.5)$ (tan, évite les pôles).
  - exp : $\mathcal{U}(-80, 80)$.
  - log, sqrt : $\mathcal{U}(10^{-15}, 10^{15})$ (échelle log-uniforme).
- **Graine fixe** : `std::mt19937(seed)` pour la reproductibilité.
- **Validation SIMD** : fp128v et fp256v sont vérifiés **bit-identiques** à
  fp128 et fp256 respectivement (même résultat, lane par lane).

## Résultats de Précision — Transcendantes

### Table MPFR (100 000 échantillons par cellule)

*Chaque type est comparé à `MPFR f(x_type)` — la référence est calculée
à partir de l'entrée exacte du type, pas d'une entrée de précision supérieure.
Les bits sont plafonnés au maximum théorique du type.*

| Fonction | Type | Min | Moy | Max | $\sigma$ | Théorique |
|:---------|:-----|----:|----:|----:|-----:|----------:|
| sin | float | 23.9 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **92.5** | **96.0** | **96.0** | **0.2** | **96** |
| | fp256 | 197.2 | 211.7 | 212.0 | 0.8 | 212 |
| cos | float | 23.9 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **92.6** | **96.0** | **96.0** | **0.2** | **96** |
| | fp256 | 196.8 | 211.8 | 212.0 | 0.7 | 212 |
| exp | float | 24.0 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **34.6** | **83.1** | **96.0** | **13.6** | **96** |
| | fp256 | 199.4 | 204.9 | 212.0 | 1.8 | 212 |
| log | float | 24.0 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **88.3** | **94.1** | **96.0** | **1.5** | **96** |
| | fp256 | 200.0 | 205.0 | 212.0 | 3.4 | 212 |
| sqrt | float | 24.0 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **93.5** | **96.0** | **96.0** | **0.1** | **96** |
| | fp256 | 210.1 | 212.0 | 212.0 | 0.1 | 212 |
| tan | float | 23.7 | 24.0 | 24.0 | 0.0 | 24 |
| | double | 53.0 | 53.0 | 53.0 | 0.0 | 53 |
| | **fp128** | **92.4** | **95.9** | **96.0** | **0.4** | **96** |
| | fp256 | 208.0 | 211.8 | 212.0 | 0.4 | 212 |

### Analyse de la Perte de Bits

La perte de bits $\delta = \text{théorique} - \text{moy}$ mesure l'écart
entre la précision nominale et la précision effectivement observée :

| Fonction | $\delta$ (fp128) | $\sigma$ (fp128) | $\delta$ (fp256) | $\sigma$ (fp256) | Source dominante de perte |
|:---------|:----------------|:-----------------|:----------------|:-----------------|:------------------------|
| sin | 0.0 | 0.2 | 0.3 | 0.8 | Plafond atteint (Extended CW) |
| cos | 0.0 | 0.2 | 0.2 | 0.7 | Idem |
| exp | **12.9** | **13.6** | 7.1 | 1.8 | Amplification $k \times \varepsilon(\ln 2)$ aux extrêmes du domaine |
| log | 1.9 | 1.5 | 7.0 | 3.4 | Convergence Newton lente pour $x \gg 1$ |
| sqrt | 0.0 | 0.1 | 0.0 | 0.1 | Plafond atteint (convergence quadratique) |
| tan | 0.1 | 0.4 | 0.2 | 0.4 | Bénéficie de sin/cos améliorés |

**Observations** :

1. **float et double atteignent systématiquement le plafond théorique.**
   Avec la référence MPFR calculée depuis la même entrée que le type testé,
   `std::sin(float)` donne 24.0 bits de précision — exactement la capacité
   du type.

2. **exp min = 34.6 bits (fp128)** — le cas le plus défavorable.  Ce
   minimum est atteint pour $|x| \approx 80$ où $k \approx 115$, amplifiant
   l'erreur de $\ln 2$ par un facteur $k$.  La dispersion élevée ($\sigma = 13.6$)
   confirme une dégradation fortement dépendante de la magnitude de l'argument.
   L'implémentation de `expm1` relèverait ce plancher à ~85 bits.

3. **sin/cos/sqrt/tan atteignent le plafond théorique** en moyenne ($\delta \leq 0.1$)
   grâce à l'Extended Cody-Waite (quintuple-double, ~265 bits de $\pi/2$),
   chemin par défaut.  Le minimum effectif est de 92.5 bits (sin)
   et 92.6 bits (cos), soit une perte de seulement 3.5 bits dans le pire cas.

## Résultats de Précision — Extended Cody-Waite

Une étude comparative de deux stratégies de réduction pour sin/cos a été
menée sur 200 000 échantillons par intervalle [[CW80]](#ref-CW80) :

| Intervalle | Stratégie | min (sin) | moy (sin) | min (cos) | moy (cos) |
|:-----------|:----------|----------:|----------:|----------:|----------:|
| $[-20, 20]$ | Standard CW | 86.6 | 98.8 | 86.2 | 98.9 |
| | **Extended CW** | **92.5** | **98.8** | **92.6** | **98.9** |
| $[-10^4, 10^4]$ | Standard CW | 74.4 | 95.1 | 75.8 | 95.1 |
| | **Extended CW** | **92.8** | **98.9** | **92.7** | **98.9** |
| $[-10^6, 10^6]$ | Standard CW | 70.3 | 88.5 | 71.2 | 88.5 |
| | **Extended CW** | **92.6** | **98.9** | **93.1** | **98.9** |
| $[-10^{15}, 10^{15}]$ | Standard CW | 84.4 | — | 84.7 | — |
| | **Extended CW** | **96.2** | — | **96.5** | — |

L'Extended CW maintient un **minimum ≥ 92.5 bits** à toutes les échelles
testées, sans restriction de domaine pratique.  Le Standard CW dégrade
significativement aux grands arguments (74 bits à $|x| < 10^4$, 70 bits à
$|x| < 10^6$) car la constante triple-double de $\pi/2$ n'a que ~96 bits
de précision, insuffisants pour la cancellation à grande échelle.

## Validation Croisée

### Fondation vs Optimisé

Les chemins fondation et optimisé sont validés bit-identiques par le test
`test_cross_validation`.  Sur des millions d'entrées aléatoires, les
tableaux de limbs produits sont strictement identiques après renormalisation.

### CPU vs GPU

L'exécution GPU est bit-identique au CPU pour les 4 opérations arithmétiques
sur 262 144 valeurs : **0 mismatch**.  Cette identité est garantie par les
drapeaux de compilation stricts (`--fmad=false` pour nvcc,
`-ffp-contract=off -frounding-math` pour le host).

## Suite de Tests

L'infrastructure de test comprend 12 suites compilées et exécutées via
CTest.  Toutes les suites passent sans échec (`12/12 pass`).

| Suite | Portée | Assertions |
|:------|:-------|:-----------|
| `test_constructors` | Constructeurs (défaut, 1-limb, 4-limb, double → fp128) | ~200 |
| `test_eft` | TwoSum, FastTwoSum, TwoProd — exactitude bit par bit | ~500 |
| `test_expansion` | Opérations `expansion<Policy>` (add, sub, mul, div) | ~1 000 |
| `test_algebra` | Propriétés algébriques (commutativité, associativité, distributivité) | ~800 |
| `test_math` | Transcendantes vs MPFR 256 bits (sin, cos, tan, exp, log, sqrt) | ~600 000 |
| `test_baseline_dd` | Double-double (DD) — référence indépendante | ~300 |
| `test_edge_cases` | Cas limites : ±∞, NaN, zéro, dénormaux | ~400 |
| `test_stress` | Opérations aléatoires en boucle longue (1M itérations) | ~1 000 000 |
| `test_convergence` | Convergence itérative (div, sqrt, log) | ~200 |
| `test_cross_validation` | Fondation vs Optimisé bit-identique | ~400 000 |
| `test_random` | Opérandes aléatoires multi-distributions | ~100 000 |
| `test_audit_toolkit` | Outils d'audit (`bias_reporter`, `correct_bits_vs_mpfr`) | ~100 |

**Total** : > 2 500 000 assertions individuelles, dont > 600 000 comparaisons
MPFR.

---

# <a id="sec-cpu"></a>Performances CPU

La précision est validée ; fp128 produit ~96 bits corrects, fp256 ~212 bits.
La question suivante est celle du **coût** : combien de temps ces calculs
prennent-ils, et comment se comparent-ils à DD, la ligne de base
historique ?  Cette section mesure latence et throughput sur CPU, quantifie
le speedup SIMD, et analyse le coût relatif des transcendantes.

## Plateforme de Test

| Composant | Spécification |
|:----------|:-------------|
| CPU | Intel Core i5-12450H (Alder Lake, 4P+4E, AVX2/FMA3) |
| Compilateur | g++ 13.3.0 (`-O2 -march=native -ffp-contract=off -frounding-math`) |
| RAM | DDR4 |
| Alimentation | Secteur, gouverneur `performance` |
| Préchauffage | 1000 itérations de calibration avant chaque mesure |
| Répétitions | 5 mesures indépendantes par point ; moyenne $\pm \sigma$ rapportées |

## Latence et Throughput Arithmétique

| Type | Bits | Add (ns $\pm \sigma$) | Sub (ns $\pm \sigma$) | Mul (ns $\pm \sigma$) | Div (ns $\pm \sigma$) | Throughput Add (Mops/s) |
|:-----|:-----|:-----|:-----|:-----|:-----|:-----|
| float | 24 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.04 ± 0.00 | 0.14 ± 0.00 | 19 333 |
| double | 53 | 0.10 ± 0.00 | 0.10 ± 0.00 | 0.07 ± 0.01 | 0.46 ± 0.00 | 10 130 |
| DD | 106 | 0.79 ± 0.00 | 0.79 ± 0.00 | 0.82 ± 0.00 | 2.66 ± 0.03 | 1 259 |
| **fp128** | **96** | **8.49 ± 0.03** | **8.59 ± 0.02** | **11.70 ± 0.05** | **104.9 ± 0.1** | **118** |
| fp128v | 96 | 2.51 ± 0.00 | 2.50 ± 0.01 | 5.35 ± 0.01 | 19.28 ± 0.03 | 399 |
| fp256 | 212 | 8.55 ± 0.03 | 8.57 ± 0.02 | 11.93 ± 0.04 | 111.8 ± 1.3 | 117 |
| fp256v | 212 | 3.26 ± 0.01 | 3.27 ± 0.00 | 6.14 ± 0.02 | 34.42 ± 0.13 | 307 |
| DDD | 212 | 16.24 ± 0.03 | 16.52 ± 0.19 | 10.69 ± 0.02 | 48.61 ± 0.12 | 62 |

*Latences en ns/op.  Les temps SIMD sont par élément (temps total / largeur SIMD).
Les coefficients de variation (CV = $\sigma/\mu$) sont tous inférieurs à 2.2%
pour les types multi-précision, confirmant la stabilité des mesures.*

### Le Verdict CPU : fp128 vs DD

La confrontation directe entre fp128 et DD — la question posée
en introduction — livre un verdict sans appel sur CPU :

fp128 (~96 bits) est 10.7× plus lent que DD (~106 bits) en add/sub.
Ce facteur résulte de deux causes cumulatives : (1) fp128 requiert
4 limbs float et des cascades de TwoSum/TwoProd, tandis que DD n'utilise
que 2 limbs double avec un algorithme plus court ; (2) les opérations
FP64 de DD offrent une latence par instruction comparable à FP32 sur
Alder Lake, annulant l'avantage de largeur de mot.

Sur CPU, 4 limbs coûtent plus cher que 2 — simple comptage d'EFT.
L'hypothèse du projet ne reposait pas sur le CPU.  Elle reposait sur le
GPU, où le ratio FP32:FP64 change radicalement la donne (cf. [§9](#sec-gpu)).

## <a id="sec-simd-arith"></a>Speedup SIMD Arithmétique

| Op | fp128v/fp128 (8 lanes) | $\eta$ | fp256v/fp256 (4 lanes) | $\eta$ |
|:---|:----------------------|:-------|:----------------------|:-------|
| Add | 3.39× | 42.4% | 2.63× | 65.8% |
| Sub | 3.43× | 42.9% | 2.62× | 65.5% |
| Mul | 2.19× | 27.3% | 1.94× | 48.6% |
| Div | 5.44× | 68.0% | 3.25× | 81.2% |

$\eta = \text{speedup} / W$ : efficacité vectorielle.

**Analyse** : la transposition AoS↔SoA, nécessaire pour convertir les
données utilisateur (AoS) en layout SIMD (SoA), est implémentée par
**shuffles AVX2** (`_mm_unpacklo/hi_ps`, `_mm_movelh/hl_ps`,
`_mm256_insertf128_ps`).  Cette transposition par shuffles registre-registre
(~30 cycles pour 8 loads contigus + 20 shuffles) est significativement
moins coûteuse qu'un scatter/gather scalaire (~80 cycles pour 32 accès
stride-4), permettant des speedups significatifs même pour les opérations
courtes.

La division atteint le meilleur speedup (5.44× pour fp128v, 68% d'efficacité)
car son algorithme itératif (~291 FLOPs) amortit pleinement le coût résiduel
de transposition.  fp256v atteint 65–81% d'efficacité sur 4 lanes,
la réduction du ratio transposition/calcul étant plus favorable.

> **Note** : les fonctions transcendantes ([§8.5](#sec-perf-trans)) obtiennent des speedups
> comparables (1.8×–2.6×) car, étant déjà compute-dominantes, elles
> bénéficient moins de l'optimisation load/store.

## <a id="sec-fp256-ddd"></a>Duel fp256 vs DDD (212 bits)

Les deux types fournissent ~212 bits de précision mais avec des architectures
différentes :

| Op | fp256 (Mops/s) | DDD (Mops/s) | Ratio fp256/DDD |
|:---|:--------------|:-------------|:---------------|
| Add | 117 ± 0.4 | 62 ± 0.1 | **1.90×** fp256 |
| Sub | 117 ± 0.3 | 61 ± 0.7 | **1.93×** fp256 |
| Mul | 84 ± 0.3 | 94 ± 0.2 | **0.90×** DDD légèrement plus rapide |
| Div | 8.9 ± 0.1 | 21 ± 0.0 | **0.43×** DDD 2.3× plus rapide |

**Avertissement méthodologique** : cette comparaison n'est pas entièrement
équitable.  fp256 utilise l'algorithme HLB optimisé (produits partiels
par niveaux, renormalisation spécialisée $N=4$), tandis que DDD est une
composition naïve récursive de paires DD — chaque opération DDD invoque
récursivement les opérations DD sans optimisation inter-niveaux.  Une
implémentation DDD optimisée (par exemple celle de Bailey et al. [[6]](#ref-6) pour
le quad-double `double`) réduirait l'écart en add/sub et pourrait
inverser le résultat.  Les ratios ci-dessus reflètent donc l'état actuel
des implémentations, non une supériorité intrinsèque de l'architecture
flat-limb sur la composition récursive.

fp256 gagne en add/sub grâce à l'algorithme flat HLB (moins de
renormalisations intermédiaires).  DDD gagne en mul/div car la composition
récursive DD×DD exploite mieux les opérations FP64 natives.

## <a id="sec-perf-trans"></a>Performance des Transcendantes

*Latence en nanosecondes par opération (ns/op pour scalaire, ns par élément pour SIMD).*

| Fonction | float | double | fp128 | fp128v (ns/e) | Sp | fp256 | fp256v (ns/e) | Sp |
|:---------|:------|:-------|:------|:-------------|:---|:------|:-------------|:---|
| sin | 2.8 | 5.2 | 4250 | 2231 | 1.9× | 4230 | 1877 | 2.3× |
| cos | 3.0 | 5.4 | 4225 | 2234 | 1.9× | 4198 | 1873 | 2.2× |
| tan | 9.2 | 5.5 | 8860 | 4657 | 1.9× | 8509 | 3818 | 2.2× |
| exp | 1.8 | 3.0 | 2267 | 1260 | 1.8× | 1664 | 808 | 2.1× |
| log | 2.2 | 2.9 | 2722 | 1445 | 1.9× | 3770 | 1773 | 2.1× |
| sqrt | 0.7 | 1.4 | 245 | 95 | **2.6×** | 397 | 178 | **2.2×** |

### Coût Relatif ×sub (Transcendantes CPU)

La métrique **×sub** (*times-slower-than-subtraction*) normalise la latence
de chaque opération par rapport à la soustraction du même type, mesurée
avec des opérandes de signe mixte (pire cas pour les EFT) :

$$\text{×sub} = \frac{t_{\text{op}}}{t_{\text{sub}}}$$

Un ×sub de 100 signifie que l'opération est 100× plus lente que la
soustraction.  Cette métrique corrige le biais de fréquence entre types :
une comparaison brute en ns favorise les types utilisant des ALU rapides.

| Fonction | fp128 ×sub | fp128v ×sub | fp256 ×sub | fp256v ×sub |
|:---------|:----------|:-----------|:----------|:-----------|
| sin | 350 | 668 | 402 | 363 |
| cos | 348 | 669 | 399 | 362 |
| tan | 730 | 1394 | 809 | 738 |
| exp | 187 | 377 | 158 | 156 |
| log | 224 | 433 | 358 | 343 |
| sqrt | 20 | 29 | 38 | 35 |

*fp128v ×sub > fp128 ×sub car l'optimisation de la transposition AoS↔SoA
par shuffles AVX2 bénéficie davantage à la soustraction (3.6× speedup
SIMD) qu'aux transcendantes (1.9× speedup SIMD) : le dénominateur
(latence sub SIMD) diminue proportionnellement plus que le numérateur
(latence transcendante SIMD), augmentant le ratio.  Ceci confirme
que les opérations arithmétiques courtes profitent le plus de
l'optimisation load/store (cf. [§8.3](#sec-simd-arith)).*

### Analyse du Speedup SIMD par Amdahl

Le speedup SIMD des transcendantes est limité par la loi d'Amdahl [[19]](#ref-19).  Soit $f$
la fraction du temps vectorisable et $W$ la largeur SIMD :

$$S = \frac{1}{(1 - f) + f/W}$$

La réduction d'argument Cody-Waite reste scalaire (le quotient entier $j$
diffère entre les lanes), représentant ~30–40% du temps total :

| Configuration | $f$ estimée | $S$ théorique | $S$ mesuré |
|:-------------|:-----------|:-------------|:----------|
| fp128v ($W = 8$), per-lane CW | 60% | 2.1× | 1.8–1.9× |
| fp128v ($W = 8$), SIMD CW | 65% | 2.3× | 1.9× |
| fp256v ($W = 4$), per-lane CW | 75% | 2.3× | 2.1–2.3× |

fp256v montre un meilleur taux d'efficacité ($\eta = 49$–81%) malgré une
largeur SIMD plus étroite (4 vs 8), car le ratio calcul SIMD / surcoût
scalaire est plus favorable (plus de termes Taylor, plus d'itérations Newton).

> **Remarque** : le modèle d'Amdahl s'applique ici aux transcendantes, où
> le calcul (Taylor/Newton) domine le temps total.  Pour l'arithmétique
> pure, la transposition AoS↔SoA optimisée par shuffles AVX2 ([§8.3](#sec-simd-arith))
> permet des speedups de 2.2×–5.4× pour fp128v et 1.9×–3.3× pour
> fp256v, le calcul étant suffisamment court pour que la transposition
> reste le facteur dominant de l'efficacité vectorielle.

---

# <a id="sec-gpu"></a>Performances GPU (CUDA)

Sur CPU, fp128 est 10.7× plus lent que DD en addition — un résultat
attendu, car 4 limbs `float` nécessitent plus d'EFT que 2 limbs `double`.
Mais le choix du `float` comme type de limb n'a pas été fait pour le CPU :
il a été fait pour le **GPU**, où les ALU FP32 sont massivement plus
nombreuses que les ALU FP64.  C'est ici que l'hypothèse centrale du projet
est mise à l'épreuve.

## Plateforme de Test

| Composant | Spécification |
|:----------|:-------------|
| GPU | NVIDIA RTX 4060 Laptop (Ada Lovelace, SM 8.9, 24 SMs, 3072 FP32 @ 2.01 GHz) |
| Peak théorique | FP32 : 12.35 TFLOPS, FP64 : ~193 GFLOPS (ratio 64:1) |
| Bande passante mémoire | 256 GB/s |
| Point d'équilibre | $\frac{12.35 \times 10^{12}}{256 \times 10^9} \approx 48$ flops/byte |
| Compilateur | nvcc 12.0 (`--fmad=false -Xcompiler=-ffp-contract=off`) |
| Configuration | $N = 262\,144$ threads, BLOCK = 256, WARMUP = 3, REPEATS = 5 |

## Le Piège du Benchmark Mémoire-Borné

Avec une seule opération par thread ($K = 1$), le benchmark GPU mesure la
bande passante DRAM, pas l'ALU : tous les types donnent ~4400 Mops/s
(plafond mémoire).

**Solution** : chaîne dépendante de $K$ opérations par thread.  L'intensité
arithmétique $\mathrm{AI} = K \times \frac{\text{FLOPs/op}}{3 \times
\text{sizeof}(T)}$ doit dépasser le point d'équilibre du GPU (~48 flops/byte)
pour révéler les performances ALU.

### Structure du Noyau GPU

Le noyau de benchmark utilise une **chaîne dépendante** de $K$ opérations
pour forcer le régime compute-bound.  Voici l'extrait du kernel d'addition
(source : `tests/gpu/bench_gpu.cu`) :

```cuda
static constexpr int K = 1000;          // dependent ops per thread

template<typename T>
__global__ void compute_add(const T* __restrict__ a,
                            const T* __restrict__ b,
                            T*       __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1                    // no unrolling → honest dep chain
    for (int k = 0; k < K; ++k)
        acc = acc + step;
    out[i] = acc;
}
```

Chaque thread lit un couple $(a_i, b_i)$ depuis la DRAM, effectue $K$
additions dépendantes (chacune attend le résultat de la précédente), et
écrit un seul résultat.  Le `#pragma unroll 1` empêche le compilateur
de pipeliner la boucle, garantissant que la latence mesurée reflète une
chaîne de dépendances réelle [[13]](#ref-13).

## <a id="sec-gpu-results"></a>Résultats Compute-Bound ($K = 1000$)

| Type | Add (Mops/s) | Sub (Mops/s) | Mul (Mops/s) | Div (Mops/s) |
|:-----|:------------|:------------|:------------|:------------|
| float | 1 295 178 | 1 584 159 | 1 576 355 | 390 155 |
| double | 80 523 | 98 177 | 97 994 | 13 554 |
| DD | 8 968 | 8 914 | 11 089 | 2 862 |
| **fp128** | **74 610** | **75 034** | **52 971** | **13 795** |
| **fp128/DD** | **8.3×** | **8.4×** | **4.8×** | **4.8×** |

Le ratio **fp128/DD = 8.3×** en addition est le résultat central de ce
projet.  Il valide l'hypothèse posée en introduction : sur une architecture
où les ALU FP32 sont 64× plus nombreuses que les ALU FP64, une expansion
4×`float` surpasse une expansion 2×`double` malgré un nombre d'opérations
élémentaires plus élevé.  L'avantage matériel (64:1) l'emporte sur le
surcoût algorithmique (50 vs 20 FLOPs par addition).

**Bit-identité** : 0 mismatch sur $4 \times 262\,144 = 1\,048\,576$
comparaisons CPU vs GPU.

## Analyse du Ratio FP32:FP64

Le ratio théorique serait :

$$\frac{\text{fp128 Mops/s}}{\text{DD Mops/s}} = \frac{\text{FP32 peak}
 / \text{FLOPs}_{fp128}}{\text{FP64 peak} / \text{FLOPs}_{DD}} =
 \frac{64 \times \text{FLOPs}_{DD}}{\text{FLOPs}_{fp128}}$$

Avec $\text{FLOPs}_{fp128\text{ add}} \approx 50$ et
$\text{FLOPs}_{DD\text{ add}} \approx 20$ :

$$\frac{64 \times 20}{50} = 25.6\times \quad \text{(théorique)}$$

L'observation de 8.3× est inférieure au théorique.  Causes probables :

1. **Blocages de pipeline** : les dépendances inter-limbs de fp128 (4 limbs)
   sont plus profondes que celles de DD (2 limbs).
2. **Pression registre** : fp128 = 4 registres float par valeur,
   réduisant l'occupancy.
3. **L'estimation de 50 FLOPs/add est conservative** — le code réel inclut
   la renormalisation et des branchements conditionnels.

## Loi d'Échelle : Sweep de $K$

Le benchmark `bench_gpu_scaling` fait varier $K$ de 1 à 50 000 pour tracer
la transition mémoire → compute :

### Addition — fp128/DD ratio vs $K$

| $K$ | fp128/DD | Régime |
|:----|:---------|:-------|
| 1 | 3.1× | Mémoire-borné (tous au plafond DRAM) |
| 5 | 6.9× | Transition |
| 10 | 7.5× | ~Compute-borné |
| 50 | 8.1× | Compute-borné |
| 200–1000 | **8.3×** | **Plateau** |
| 5000 | 7.7× | Légère baisse (pression registres/cache) |

### Multiplication — fp128/DD ratio vs $K$

| $K$ | fp128/DD | Régime |
|:----|:---------|:-------|
| 1 | 2.6× | Mémoire-borné |
| 10 | 4.5× | Transition |
| 100–1000 | **4.8×** | **Plateau** |
| 5000 | 4.3× | Baisse |

Le ratio addition sature à ~8.3× et le ratio multiplication à ~4.8×.
L'écart (8.3× vs 4.8×) reflète la complexité relative : fp128 mul fait
~100 FLOPs (vs ~40 pour DD mul, ratio $\frac{64 \times 40}{100} \approx 25.6$
théorique), mais les dépendances croisées entre limbs réduisent l'ILP
effective.

## <a id="sec-gpu-trans"></a>Transcendantes GPU — fp128 ($K_{\text{math}} = 20$)

La métrique ×sub, définie en [§8.5](#sec-perf-trans), est utilisée ici dans le contexte GPU
pour comparer l'efficacité relative des transcendantes fp128 sur GPU vs CPU.

| Fonction | ms/kernel | Mops/s | ns/op | ×sub |
|:---------|:---------|:-------|:------|:-----|
| sin | 10.6 | 497 | 2.0 | 151× |
| cos | 11.3 | 464 | 2.2 | 162× |
| tan | 27.6 | 190 | 5.3 | 395× |
| exp | 4.7 | 1 123 | 0.9 | 67× |
| log | 7.0 | 748 | 1.3 | 100× |
| sqrt | 1.5 | 3 475 | 0.3 | 22× |

Le GPU est ~2× plus efficace pour les transcendantes (en ratio ×sub) que
le CPU (par exemple, sin GPU : 151×sub vs sin CPU : 350×sub), car la
divergence de branchement est gérée par masquage au niveau du warp, tandis
que le CPU subit des mauvaises prédictions de branchement.

---

# <a id="sec-automate"></a>Automate Pondéré d'Opérateurs

## Motivation

Les résultats GPU confirment l'hypothèse : fp128 domine DD de 8.3× en
régime compute-bound.  Mais les sections précédentes mesurent la précision
de chaque opération **isolément** — un seul appel à `add`, `mul`, etc.
Dans un programme réel, les opérations s'enchaînent :  le résultat d'une
multiplication est passé à une addition, puis à une division.  Une question
naturelle se pose :

> *La précision d'un résultat intermédiaire dépend-elle de l'opération
> qui l'a produit, et cette dégradation se propage-t-elle à l'opération
> suivante ?*

Pour y répondre, nous modélisons les enchaînements d'opérateurs fp128 sous
la forme d'un **automate pondéré à 4 nœuds** (add, sub, mul, div) et
16 transitions, où le poids d'une transition `prev → curr` est la perte
de bits mesurée empiriquement.

**Ce n'est pas un modèle de Markov** : les opérateurs fp128 sont
déterministes (pas de mesure de probabilité).  C'est un graphe orienté
pondéré répondant à la question : *combien de bits coûte cette séquence
d'opérations ?*

## Méthodologie

### Générateur d'Entrées

Chaque valeur fp128 est produite par bit-cast uniforme :

```cpp
std::mt19937 rng(seed);                // 32-bit Mersenne Twister
for (int i = 0; i < 4; ++i) {
    uint32_t w = rng();
    std::memcpy(&f[i], &w, sizeof(float));   // bit-cast
    if (!std::isfinite(f[i])) { bad = true; break; }
}
v.limb[0..3] = f[0..3];
v.renormalize();                       // Hida-Li-Bailey deux passes
```

Ce générateur couvre uniformément tout l'espace des exposants et mantisses
float, sans aucun biais vers des cas bien ou mal conditionnés.

### Justification du Choix du Générateur

Le choix du générateur d'entrées est critique pour l'objectivité de
l'automate.  Deux alternatives ont été considérées et rejetées :

| Approche | Problème |
|:---------|:---------|
| MPFR structuré, `uniform_real_distribution(0.5, 1.0)` | Biais vers les entrées bien conditionnées ; la division apparaît quasi-parfaite |
| Entrées adversariales spécifiques par opération | Biais opposé ; comparaisons inter-opérations sans valeur |

Le bit-cast uniforme (`uint32 → float`) élimine ces biais : il couvre
uniformément tout l'espace des exposants et mantisses, et le même
triplet $(a,b,c)$ est testé sur les 16 transitions.

### Oracle et Métrique

- Oracle : MPFR 384 bits.
- Métrique : $\text{bits perdus} = \max(0,\, 96 - \text{bits corrects})$.
- Équité : le même triplet $(a, b, c)$ est testé à travers les 16
  combinaisons `prev(a, b) → curr(résultat, c)`, garantissant que les
  différences proviennent exclusivement des opérations.

## Résultats — Nœuds (Opérations Isolées)

| Op | Moyenne | p50 | p95 | n\_ok | n\_bad |
|:---|--------:|----:|----:|------:|-------:|
| add | 0.27 b | 0.00 | 0.00 | 9 996 | 2 |
| sub | 0.27 b | 0.00 | 0.00 | 9 989 | 9 |
| mul | 4.63 b | 0.00 | 21.4 b | 3 026 | **6 972** |
| div | 6.94 b | 0.00 | 44.7 b | 9 791 | 207 |

**Observations** :

- **add/sub** sont quasi-exacts pour des entrées aléatoires ($p50 = p95 = 0$).
  La perte ne se produit que lors de cancellation catastrophique, rare avec
  des entrées uniformément aléatoires.
- **n\_bad(mul) = 6 972 / 10 000** : deux floats 32 bits aléatoires
  débordent fréquemment en fp128 multiplication.  Les statistiques portent
  sur les 3 026 cas non-débordants.
- **div** perd plus de bits que mul en moyenne (6.94 vs 4.63) car la
  division itérative accumule les erreurs de reste.

## Résultats — Arêtes (Enchaînements)

| De → Vers | Moyenne | p50 | p95 |
|:----------|--------:|----:|----:|
| add → add | 0.40 b | 0.00 | 0.00 |
| add → sub | 0.40 b | 0.00 | 0.00 |
| add → mul | 3.21 b | 0.00 | 19.8 b |
| add → div | 1.66 b | 0.00 | 14.9 b |
| sub → add | 0.40 b | 0.00 | 0.00 |
| sub → sub | 0.40 b | 0.00 | 0.00 |
| sub → mul | 3.22 b | 0.00 | 20.0 b |
| sub → div | 1.67 b | 0.00 | 14.9 b |
| mul → add | 2.63 b | 0.00 | 18.8 b |
| mul → sub | 2.64 b | 0.00 | 18.8 b |
| mul → mul | 8.23 b | 0.14 | 25.9 b |
| mul → div | 8.92 b | 0.00 | 42.4 b |
| div → add | 0.63 b | 0.00 | 2.24 |
| div → sub | 0.64 b | 0.00 | 2.30 |
| div → mul | 10.1 b | 0.00 | 54.1 b |
| **div → div** | **37.3 b** | **26.3 b** | **96.0 b** |

### Heatmap de Perte de Bits

![Heatmap de perte de bits par transition d'opérateur fp128 (mean / p50 / p95)](figures/fp128_operator_heatmap.png)

*Colonnes : opération courante. Lignes : opération précédente. Valeurs : bits perdus contre oracle MPFR 384 bits.*

### Graphe de l'Automate

![Graphe dirigé de l'automate d'opérateurs fp128 — chaque arc représente une transition et indique la perte moyenne de bits](figures/fp128_operator_automaton.png)

*Chaque nœud est un opérateur (add, sub, mul, div) ; chaque arc pondéré indique la perte moyenne de bits lors d'une transition.  Les arcs verts ($\leq 1$ bit perdu) sont bénins ; les arcs rouges ($\geq 8$ bits) signalent un risque de dégradation.*

## Interprétation

| Observation | Explication |
|:------------|:------------|
| `div → div` : 37 bits perdus en moyenne | Deux divisions consécutives avec diviseurs aléatoires amplifient les erreurs de reste de la division longue itérative. |
| `mul → mul/div` ≈ 8–9 b | Après une multiplication, l'expansion peut contenir des bits « mal placés » entre limbs, perturbant les opérations non-linéaires suivantes. |
| `mul → add/sub` ≈ 2.6 b | L'addition étant linéaire, elle ne propage que partiellement la dégradation d'une entrée issue d'une multiplication. |
| `add/sub → add/sub` ≈ 0.4 b | Pas d'effet de séquence : l'addition ne perturbe pas l'entrée de l'opération suivante. |
| `div → add/sub` ≈ 0.6 b | L'addition absorbe la dégradation résiduelle d'une division sans l'amplifier. |

**Recommandation** : les séquences de divisions consécutives doivent être
évitées sans renormalisation explicite intermédiaire.  Lorsque la précision
est critique, l'insertion d'une opération stabilisante (addition ou
soustraction, dont la perte mesurée est $\leq 0.7$ bit en moyenne) entre
deux divisions suffit à contenir la dégradation.

---

# <a id="sec-autocritique"></a>Autocritique, Limites et Recommandations

Tout projet d'ingénierie numérique comporte des limites — choix
non explorés, approximations assumées, contraintes matérielles.  Cette
section les recense et formule six recommandations pratiques pour
l'utilisation et l'extension de la bibliothèque.

## Réflexion Personnelle — Humilité face aux Méthodes Établies

À plusieurs reprises au cours de ce projet, j'ai tenté de
**remettre en question les méthodes établies** en arithmétique
flottante — convaincu que je pouvais trouver des approches plus
rapides, plus précises, ou les deux à la fois.  J'ai échoué.

Concrètement : j'ai implémenté une réduction de Payne-Hanek en
pensant qu'elle surpasserait Cody-Waite étendu — elle produisait
moins de bits de précision.  J'ai tenté d'utiliser la formule
algébrique $\cos(2\theta) = 2\cos^{2}\theta - 1$ au lieu du
passage par $\sqrt{\,}$ — elle accumulait plus d'erreurs.
J'ai cherché des raccourcis dans la renormalisation — ils
violaient l'invariant de non-chevauchement.

Chaque fois, les algorithmes publiés par Dekker, Knuth, Hida,
Shewchuk et les autres se sont révélés **meilleurs que mes
intuitions**.  Le constat est sans appel : il me manque des
fondements en analyse numérique et en théorie de l'arrondi
que ces chercheurs maîtrisent.  Ce n'est pas une lacune de
surface — c'est une pièce fondamentale dont l'absence déforme
mon intuition sur ce qui "devrait marcher" et m'amène à
proposer des variantes qui, au final, sont inférieures aux
méthodes canoniques.

Cette expérience a été, paradoxalement, la leçon la plus
précieuse du projet : elle m'a montré l'ampleur de ce que
je ne sais pas encore, et a orienté mes priorités d'étude
pour la suite.

## Limites Structurelles Identifiées

### Performances

1. **Efficacité SIMD arithmétique limitée par la transposition AoS↔SoA.**
   Malgré l'optimisation par shuffles AVX2, le coût résiduel de
   transposition (~30 cycles) empêche d'atteindre le maximum théorique
   ($W\times$ = 8× / 4×).  Les speedups mesurés (2.2×–5.4× pour fp128v,
   1.9×–3.3× pour fp256v) restent sous le plafond de 8× et 4×
   respectivement.

2. **Efficacité SIMD transcendante également limitée (~1.9× sur 8 lanes).**
   La réduction d'argument per-lane constitue un facteur limitant
   additionnel.  Même vectorisée (SIMD CW), elle n'apporte qu'un gain de
   +8.2%, car la réduction ne représente que ~15% du coût total.  La
   vectorisation du cœur Taylor est intrinsèquement contrainte par les
   dépendances de données sérielles dans l'évaluation de Horner.

3. **Ratio GPU fp128/DD = 8.3× vs 25.6× théorique.**
   Les dépendances inter-limbs et la pression registre réduisent l'ILP GPU.
   Un profiling Nsight Compute serait nécessaire pour distinguer les causes
   exactes.

### Précision

4. **exp min = 34.6 bits (fp128).**
   Pas de `expm1` ni `log1p` implémentés pour le régime $x \approx 0$
   où la cancellation détruit la précision relative.

5. **Biais d'opérandes dans les benchmarks.**
   Les benchmarks existants utilisent majoritairement des opérandes à un
   seul limb actif (`fp128(1.0f)`).  Les throughputs reportés sont par
   conséquent susceptibles de surestimer les performances pour les
   opérandes « durs » (4 limbs actifs, écart d'exposant extrême).  Un
   audit systématique via le toolkit (`bias_reporter`,
   `util/mpfr_bridge.hpp`) est requis pour quantifier cet écart.

6. **fp256 non validé contre MPFR 512 bits.**
   La validation fp256 actuelle est interne (référence vs optimisé).
   Un oracle MPFR 512 bits fournirait une validation externe indépendante.

### Architecture

7. **Payne-Hanek exploré puis abandonné.**
   Une réduction de Payne-Hanek a été implémentée en phase de
   développement mais a produit une précision minimale inférieure
   à celle d'Extended CW (~85 bits vs 92.5 bits, cf. [§6.3](#sec-sub-reduction)) ;
   l'implémentation a été retirée du code final.

8. **La comparaison fp256 vs DDD est biaisée.**
   DDD utilise une implémentation naïve (DD récursif), alors que fp256
   utilise des formules HLB optimisées.  Une implémentation DDD optimisée
   (Bailey et al.) rendrait la comparaison plus équitable.

## Pistes d'Amélioration

| # | Amélioration | Gain estimé | Difficulté |
|:--|:-------------|:-----------|:-----------|
| 1 | `expm1` / `log1p` | exp min : 34.6 → ~85 bits | Moyenne |
| 2 | GPU fp256 sur datacenter (A100, FP64:FP32 = 1:2) | fp256 compétitif avec DD | Matériel requis |
| 3 | Audit d'opérandes (`bias_reporter`) sur tous les benchmarks | Détection de biais | Faible |
| 4 | Profiling Nsight Compute pour le GPU | Diagnostic ILP/occupancy | Moyenne |
| 5 | Support AVX-512 (16 lanes float) | ~1.5× vs AVX2 | Moyenne |
| 6 | Port ARM NEON | Portabilité mobile/embedded | Moyenne |

## Recommandations

Les recommandations suivantes découlent directement des résultats
expérimentaux présentés dans les sections [§7](#sec-validation)–[§10](#sec-automate).

### R1 — Choix du Type selon le Contexte d'Exécution

| Contexte | Type recommandé | Justification |
|:---------|:---------------|:-------------|
| GPU consumer (Ada, Turing) | **fp128** | Ratio FP32:FP64 = 64:1 ; fp128/DD = 8.3× en add ([§9.3](#sec-gpu-results)) |
| GPU datacenter (A100, H100) | fp256 | Ratio FP64:FP32 = 1:2 ; fp256 exploite les ALUs FP64 |
| CPU scalaire, ~96 bits requis | fp128 | ~96 bits de mantisse, 16 B de stockage |
| CPU scalaire, ~212 bits requis | fp256 | HLB optimisé ; 1.9× plus rapide que DDD en add/sub ([§8.4](#sec-fp256-ddd)) |
| CPU SIMD, throughput critique | fp128v/fp256v | Speedup 2.2×–5.4× arithmétique ([§8.3](#sec-simd-arith)), 1.8×–2.6× transcendantes ([§8.5](#sec-perf-trans)) ; layout SoA requis |
| Validation numérique | fp256 + MPFR 512 | fp256 comme référence intermédiaire, MPFR comme oracle |

### R2 — Séquençage des Opérations

Les résultats de l'automate d'opérateurs ([§10](#sec-automate)) établissent une hiérarchie
de stabilité par enchaînement :

| Priorité | Règle | Perte mesurée |
|:---------|:------|:-------------|
| **Impérative** | Ne jamais enchaîner `div → div` sans renormalisation intermédiaire | 37 bits moy., $p_{95}$ = 96 bits |
| Forte | Intercaler add/sub entre deux multiplications consécutives | `mul → mul` : 8.2 bits moy. |
| Faible | Libre séquençage pour add/sub entre eux | `add/sub → add/sub` : $\leq$ 0.5 bit |

Pour les algorithmes itératifs (raffinement de Newton, correction résiduelle),
cette hiérarchie implique de structurer les boucles de manière à ce que
l'accumulation finale soit une addition, non une division.

### R3 — Drapeaux de Compilation

Toute compilation utilisant aXp **doit** respecter les contraintes
suivantes, sous peine d'invalider les preuves d'exactitude des EFT :

| Contrainte | GCC/Clang | nvcc |
|:-----------|:----------|:-----|
| Interdiction de contraction FMA implicite | `-ffp-contract=off` | `--fmad=false` |
| Arrondi conforme IEEE-754 | `-frounding-math` | `-Xcompiler=-frounding-math` |
| Interdiction de fast-math | Ne **pas** utiliser `-ffast-math` | Ne **pas** utiliser `--use_fast_math` |
| Standard C++ | `-std=c++23` | `--std=c++20` |

L'omission de `-ffp-contract=off` est la cause la plus fréquente de
divergence entre plateforme : le compilateur fusionne `a*b+c` en FMA
de manière non déterministe, modifiant les résultats de TwoSum.

### R4 — Domaine des Transcendantes

| Fonction | Domaine de confiance ($\geq$ 90 bits) | Domaine étendu ($\geq$ 85 bits) | Action hors domaine |
|:---------|:-------------------------------------|:-------------------------------|:-------------------|
| sin, cos | $|x| < 10^{6}$ (Extended CW) | $|x| < 10^{15}$ | Vérifier la précision applicative |
| exp | $|x| < 50$ | $|x| < 80$ | Implémenter `expm1` pour $x \approx 0$ |
| log | $x > 10^{-10}$ | $x > 0$ | Implémenter `log1p` pour $x \approx 1$ |
| sqrt | tout $x > 0$ | — | Aucune restriction |
| tan | $|x| < 1.5$ (loin des pôles) | $|x| < 10^{6}$ | Éviter $x \approx (2k+1)\pi/2$ |

### R5 — Déploiement GPU

1. **Intensité arithmétique** : s'assurer que $K > 50$ opérations par
   thread pour atteindre le régime compute-bound ([§9.5](#sec-gpu-trans)).  En dessous,
   le benchmark mesure la bande passante DRAM, non les ALUs.
2. **Bit-identité** : compiler le host et le device avec les mêmes
   drapeaux FP stricts (R3).  Valider par `test_gpu` avant le déploiement.
3. **fp128 vs DD** : préférer fp128 sur toute architecture où
   FP32:FP64 $\geq$ 8:1 (Ada consumer, Turing consumer, Ampere consumer).
   Au-delà de ce ratio, le gain de fp128 sur DD dépasse 2× en add.

### R6 — Extension de la Bibliothèque

Pour tout développeur ajoutant un nouvel opérateur ou un nouveau backend :

1. **Implémenter d'abord le chemin fondation** (algorithme générique N-limbs),
   en le validant contre l'oracle MPFR avec $\geq$ 100 000 échantillons.
2. **Puis optimiser** pour $N = 4$, en vérifiant la bit-identité avec le
   chemin fondation via `test_cross_validation`.
3. **Ajouter la transition à l'automate** : mesurer le bit-loss de toutes
   les combinaisons `prev → new_op` et `new_op → next` avant de documenter
   la précision de l'opérateur.
4. **Respecter la chaîne de confiance** ([§4.5](#sec-chaine-confiance)) :
   MPFR $\rightarrow$ Fondation $\rightarrow$ Optimisé $\rightarrow$ SIMD/GPU.

---

# <a id="sec-ia"></a>Rôle de l'Intelligence Artificielle

Ce projet a été réalisé avec l'assistance d'un agent IA
(GitHub Copilot / Claude) utilisé comme **outil de productivité,
de relecture et de vérification**.  Cette section documente
honnêtement la nature et l'étendue de cette assistance.

## Biais Cognitifs et Second Regard

Le développement solo d'une bibliothèque numérique induit
naturellement un **biais de confirmation** : convaincu
de la correction de mon implémentation, je tendais à écrire des tests
qui confirmaient mes attentes plutôt que de véritablement tenter
de mettre en échec l'algorithme.  Plusieurs exemples concrets
illustrent ce phénomène au cours du projet :

- **Mesure de précision biaisée** : le benchmark de précision MPFR
  mesurait initialement tous les types (fp128, fp256, DD) contre la
  même référence fp128, au lieu de comparer chaque type contre sa
  propre référence MPFR à précision supérieure.  L'erreur passait
  inaperçue car les résultats « semblaient raisonnables ».  L'IA,
  en relisant le code source du benchmark, a identifié
  l'incohérence et proposé la correction.

- **Données d'automate obsolètes** : quatre valeurs de bit-loss
  dans les arêtes de l'automate d'opérateurs ne correspondaient pas
  aux résultats réellement produits par l'exécutable.  Le biais
  de confirmation empêchait de remettre en question des chiffres
  « déjà validés ».  L'IA les a détectés lors d'une lecture croisée
  rapport / données CSV.

- **Formule de reconstruction cos(2θ)** : le rapport décrivait
  $\cos(2\theta) = 2\cos^2\theta - 1$, alors que le code utilise
  délibérément $\cos(2\theta) = \sqrt{1 - \sin^2(2\theta)}$ pour
  éviter l'accumulation d'erreurs.  Je n'avais pas remarqué
  l'incohérence car la formule algébrique « semblait correcte ».

L'IA a joué le rôle de **second observateur impartial**, dépourvu
des biais d'attachement au code.  Chaque relecture croisée
code ↔ rapport a révélé des incohérences que je n'aurais
pas détectées seul, ou que j'aurais détectées beaucoup plus tard.

## Accélération du Throughput

L'assistance IA a multiplié la productivité sur plusieurs axes :

- **Débogage rapide** : l'identification de bugs subtils
  (erreurs d'arrondi, cas limites numériques, indices off-by-one
  dans les boucles EFT) qui auraient nécessité des heures de
  traçage manuel a été réalisée en quelques minutes par analyse
  statique du code.

- **Implémentation accélérée** : les algorithmes de référence
  (Cody-Waite étendu, Newton-Héron compensé, transposition
  AoS↔SoA par shuffles AVX2) ont été implémentés plus rapidement
  grâce à l'IA qui proposait des structures de code correctes
  à partir des descriptions algorithmiques.

- **Présentation des résultats** : la mise en forme des tableaux
  de benchmark, des graphiques de scaling GPU et des figures
  d'automate (heatmap, graphe orienté) a été largement assistée
  par l'IA, permettant de produire des visualisations
  publication-ready en peu de temps.

- **Rédaction du rapport** : la structuration du rapport, la
  correction linguistique, la cohérence des notations
  mathématiques et l'ajout systématique de références
  bibliographiques ont été accélérés par l'IA.

## Tests : Conception Humaine, Automatisation IA

La stratégie de test illustre une **division du travail** explicite :

1. **Conception humaine** : j'ai défini les invariants à
   vérifier (non-chevauchement, ordre des limbs, bit-identité
   fondation/optimisé, précision MPFR ≥ seuil), choisi les
   distributions d'entrées (uniformes, subnormales, cas limites)
   et écrit les premiers tests unitaires établissant la
   méthodologie.

2. **Automatisation IA** : à partir de ces tests initiaux servant
   de modèle, l'IA a généré les tests restants par extension
   systématique — couvrant toutes les combinaisons d'opérateurs,
   les cas limites (zéro, infini, NaN, subnormaux), les tests de
   stress à grand volume, et les tests de convergence.  Les 12
   suites de tests résultantes (12/12 pass) couvrent un espace
   d'entrées beaucoup plus large que ce qui aurait été écrit
   manuellement dans le temps imparti.

3. **Validation croisée** : l'IA a également conçu le framework
   `test_cross_validation` qui vérifie la bit-identité entre les
   chemins fondation et optimisé, ainsi que le test de l'automate
   d'opérateurs (`test_fp128_operator_automaton`) qui mesure le
   bit-loss sur 10 000 échantillons aléatoires.

## Limites de l'Assistance IA

L'IA n'est pas infaillible.  Plusieurs cas ont nécessité une
correction humaine :

- Des suggestions de « optimisation » qui auraient violé les
  hypothèses IEEE-754 (réordonnancement d'opérations flottantes).
- Des hallucinations sur des propriétés numériques (par exemple,
  surestimation de la précision atteignable par un algorithme).
- La nécessité de valider chaque suggestion contre l'exécution
  réelle (`ctest`, benchmarks) plutôt que de l'accepter
  aveuglément.

Mon rôle reste celui de **décideur final** : chaque
modification proposée par l'IA a été comprise, vérifiée et
validée avant intégration.  L'IA est un multiplicateur de
productivité, pas un substitut au jugement d'ingénierie.

---

# <a id="sec-conclusion"></a>Conclusion

Ce travail partait d'une question simple : peut-on remplacer le
double-double (DD, 2×`double`, ~106 bits) — la solution classique de
précision étendue — par une expansion 4×`float` (~96 bits) qui exploite
les massives ALU FP32 des GPU modernes ?  La bibliothèque aXp répond
par l'affirmative, sous condition : **fp128 domine DD sur GPU (8.3× en
addition) mais le cède sur CPU (10.7× plus lent)**.  Le choix entre les
deux types est donc un choix d'architecture cible, formalisé dans la
matrice de sélection R1 ([§11](#sec-autocritique)).

Les résultats quantitatifs confirment cette conclusion :

1. **Le double chemin arithmétique** (fondation générique N-limbs et
   optimisé spécialisé 4-limbs) est validé bit-identique sur des millions
   d'entrées, démontrant que la spécialisation pour la performance ne
   compromet pas la correction.

2. **Le type fp128** (4×float, ~96 bits) atteint le plafond théorique de
   précision (96.0 bits en moyenne) pour sin, cos, sqrt et tan, et une
   moyenne de 83.1 bits pour exp (minimum 34.6 bits aux extrêmes) et
   94.1 bits pour log.  Chaque type est validé contre sa propre référence
   MPFR (même entrée, même type).  L'écart-type ($\sigma$) varie de 0.1 bits
   (sqrt, très stable) à 13.6 bits (exp, fortement dépendant de l'argument).

3. **La vectorisation SIMD** fournit un speedup de 2.2×–5.4× pour
   l'arithmétique (add, sub, mul, div) et 1.8×–2.6× pour les transcendantes
   sur 8 voies AVX2 float.  La transposition AoS↔SoA par shuffles
   SSE/AVX2 est le facteur clé de ces gains en arithmétique.

4. **Le portage GPU** démontre un avantage de 8.3× (add) et 4.8× (mul)
   par rapport à DD sur la RTX 4060, exploitant le ratio FP32:FP64 = 64:1
   de l'architecture Ada Lovelace consumer.

5. **L'automate d'opérateurs** révèle que l'enchaînement `div → div`
   est le seul enchaînement critique (37 bits perdus en
   moyenne, p95 = 96 bits = perte totale), tandis que add/sub stabilisent
   systématiquement la chaîne.

6. **La cohérence** CPU ↔ GPU est totale : 0 mismatch sur 1 048 576
   comparaisons, grâce aux drapeaux de compilation FP strictes.

L'approche par expansion de limbs float tire un avantage structurel des
architectures modernes où le ratio FP32:FP64 favorise les opérations
FP32 : un facteur 64:1 sur GPU Ada Lovelace consumer, et un facteur 2:1
en largeur SIMD sur CPU AVX2 (8 lanes float vs 4 lanes double).

**Perspectives.**  Le verdict « fp128 gagne sur GPU, DD gagne sur CPU »
ouvre la question naturelle de la portabilité de ce résultat.  Les
recommandations formulées en [§11](#sec-autocritique) identifient trois axes prioritaires :
(1) l'implémentation de `expm1` et `log1p` relèverait le plancher de
précision de l'exponentielle de 34.6 à ~85 bits (difficulté moyenne,
gain immédiat) ;
(2) l'adoption d'un layout SoA natif pour les données utilisateur
éliminerait le coût résiduel de transposition, portant le speedup SIMD
arithmétique au-delà de 3.4× vers le maximum théorique de 8×
(difficulté élevée, impact systémique) ;
(3) le portage sur GPU datacenter (A100, ratio FP64:FP32 = 1:2) et le
profiling Nsight Compute sont nécessaires pour valider les prédictions
de performance au-delà de l'architecture consumer testée.
Plus généralement, la méthodologie de l'automate pondéré d'opérateurs
([§10](#sec-automate)) pourrait être appliquée à d'autres bibliothèques multi-précision
(QD, CAMPARY) pour établir des comparaisons de stabilité séquentielle.

---

# <a id="sec-references"></a>Références

<a id="ref-1"></a>[1] Dekker, T.J. (1971). « A floating-point technique for extending the
available precision. » *Numerische Mathematik*, 18(3), 224–242.

<a id="ref-2"></a>[2] Knuth, D.E. (1997). *The Art of Computer Programming, Volume 2:
Seminumerical Algorithms.* 3e édition, Addison-Wesley. Section 4.2.2.

<a id="ref-3"></a>[3] Priest, D.M. (1992). « On Properties of Floating Point Arithmetics:
Numerical Stability and the Cost of Accurate Computations. » Thèse de
doctorat, University of California, Berkeley.

<a id="ref-4"></a>[4] Shewchuk, J.R. (1997). « Adaptive Precision Floating-Point Arithmetic
and Fast Robust Geometric Predicates. » *Discrete & Computational Geometry*,
18(3), 305–363.

<a id="ref-5"></a>[5] Hida, Y., Li, X.S., Bailey, D.H. (2001). « Algorithms for Quad-Double
Precision Floating Point Arithmetic. » *Proceedings of the 15th IEEE
Symposium on Computer Arithmetic (ARITH-15)*.

<a id="ref-6"></a>[6] Hida, Y., Li, X.S., Bailey, D.H. (2000). « Quad-Double Arithmetic:
Algorithms, Implementation, and Application. » Technical Report LBNL-46996,
Lawrence Berkeley National Laboratory.

<a id="ref-7"></a>[7] Joldes, M., Muller, J.-M., Popescu, V. (2017). « Tight and Rigorous
Error Bounds for Basic Building Blocks of Double-Word Arithmetic. »
*ACM Transactions on Mathematical Software*, 44(2), Article 15.

<a id="ref-8"></a>[8] Muller, J.-M., et al. (2018). *Handbook of Floating-Point Arithmetic.*
2e édition, Birkhäuser.

<a id="ref-9"></a>[9] Ogita, T., Rump, S.M., Oishi, S. (2005). « Accurate Sum and Dot
Product. » *SIAM Journal on Scientific Computing*, 26(6), 1955–1988.

<a id="ref-10"></a>[10] MPFR Library. The GNU MPFR Library. https://www.mpfr.org/

<a id="ref-11"></a>[11] Boost.Multiprecision. https://www.boost.org/doc/libs/release/libs/multiprecision/

<a id="ref-12"></a>[12] IEEE 754-2019. « IEEE Standard for Floating-Point Arithmetic. »
IEEE Std 754-2019.

<a id="ref-13"></a>[13] NVIDIA Corporation. *CUDA C++ Programming Guide*, Version 12.0 (2023).
https://docs.nvidia.com/cuda/cuda-c-programming-guide/

<a id="ref-14"></a>[14] Payne, M.H., Hanek, R.N. (1983). « Radian Reduction for
Trigonometric Functions. » *ACM SIGNUM Newsletter*, 18(1), 19–24.
https://doi.org/10.1145/1057600.1057602

<a id="ref-CW80"></a>[CW80] Cody, W.J., Waite, W.M. (1980). *Software Manual for the Elementary
Functions.* Prentice-Hall.

<a id="ref-15"></a>[15] Wikipedia contributors. « Double-double (arithmetic). »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Quadruple-precision_floating-point_format#Double-double_arithmetic

<a id="ref-16"></a>[16] Wikipedia contributors. « Kahan summation algorithm. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Kahan_summation_algorithm

<a id="ref-17"></a>[17] Wikipedia contributors. « Floating-point arithmetic — IEEE 754. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/IEEE_754

<a id="ref-18"></a>[18] Wikipedia contributors. « Error-free transformations (TwoSum, TwoProd). »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/2Sum

<a id="ref-19"></a>[19] Wikipedia contributors. « Amdahl's law. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Amdahl%27s_law

<a id="ref-20"></a>[20] Wikipedia contributors. « Newton's method. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Newton%27s_method

<a id="ref-21"></a>[21] Wikipedia contributors. « Taylor series. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Taylor_series

<a id="ref-22"></a>[22] Wikipedia contributors. « Multiply–accumulate operation — Fused multiply–add. »
*Wikipedia, The Free Encyclopedia.*
https://en.wikipedia.org/wiki/Multiply%E2%80%93accumulate_operation#Fused_multiply%E2%80%93add

---

# <a id="sec-annexes"></a>Annexes

## Annexe A — Build & Exécution

```bash
# -- Configuration CPU --
cmake -B build -DAXP_BUILD_TESTS=ON -DAXP_BUILD_BENCHMARKS=ON
cmake --build build

# -- Configuration avec GPU --
cmake -B build -DAXP_BUILD_GPU=ON -DAXP_BUILD_TESTS=ON \
               -DAXP_BUILD_BENCHMARKS=ON
cmake --build build

# -- Tests (12/12 pass) --
cd build && ctest --output-on-failure

# -- Benchmarks CPU --
./bench_comprehensive      # 8 types × 4 ops arithmétique
./bench_math               # transcendantes (précision MPFR + vitesse)

# -- Benchmarks GPU --
./bench_gpu                # fp128 vs DD (K=1000)
./bench_gpu_scaling        # dense K sweep step 32 (1..50K) + grid sweep
                           # args: [N=65536] [K_step=32] [K_max=50000]

# -- Automate d'opérateurs --
./test_fp128_operator_automaton --samples 10000 --out-dir build/automata
mkdir -p ../docs/figures
python3 tests/automata/plot_fp128_operator_automaton.py \
    --input-dir build/automata --output-dir ../docs/figures

# -- Dépendances --
# apt install libmpfr-dev libgmp-dev  (pour bench_math et automate)
```

## Annexe B — Hypothèses IEEE-754 et Drapeaux de Compilation

| Hypothèse | Requise | Notes |
|:----------|:--------|:------|
| Conformité IEEE-754 | **Oui** | Binary32 (float) et Binary64 (double) |
| Arrondi au plus proche pair | **Oui** | Mode d'arrondi par défaut ; toutes les preuves EFT en dépendent |
| Pas de réordonnancement fast-math | **Oui** | Le compilateur ne doit pas réordonner les opérations FP |
| Arrondi déterministe | **Oui** | Mêmes entrées → mêmes sorties, toujours |
| Disponibilité FMA | Optionnel | Détecté à la compilation |

| Compilateur | Drapeaux requis |
|:------------|:---------------|
| GCC/Clang | `-std=c++23 -ffp-contract=off -frounding-math` |
| nvcc | `--fmad=false -Xcompiler=-ffp-contract=off -Xcompiler=-frounding-math` |

## Annexe C — Sources de Données

| Source | Contenu |
|:-------|:--------|
| `bench_comprehensive` | 8 tables : throughput ±σ, latence ±σ, CV%, SIMD, duels |
| `bench_math` | Précision MPFR (per-type ref + σ + cap) + vitesse transcendantes |
| `bench_gpu` | fp128 vs DD compute-bound ($K = 1000$) + correctness |
| `bench_gpu_scaling` | Dense $K$ sweep step 32 ($1 \ldots 50\text{K}$, ~1564 pts) + grid sweep |
| `bench_fp256_vs_qd` | fp256/DDD/MFP32 comparaison |
| `test_fp128_operator_automaton` | Automate pondéré 4 nœuds, bit-loss vs MPFR 384 bits |

## Annexe D — Récapitulatif des Techniques Clés

| Technique | Localisation | Rôle |
|:----------|:------------|:-----|
| TwoSum / FastTwoSum | `eft/scalar.hpp` | Transformations exactes, base de toute l'arithmétique |
| TwoProd via FMA | `eft/scalar.hpp` | Produit exact en 1 instruction FMA |
| Renorm Hida-Li-Bailey | `arithmetic/optimized.ipp` | Maintient l'invariant d'ordre des limbs |
| Policy Pattern | `core/policy.hpp` | Scalaire ↔ SIMD sans duplication de code |
| Layout SoA | `fp128v`, `fp256v` | EFT vectorisées sur 8 / 4 lanes |
| Cody-Waite Extended | `math/functions128.hpp` | Réduction d'argument précise ($\pi/2$ quintuple-double) |
| Sub-réduction + double-angle | `math/functions128.hpp` | Convergence rapide du Taylor |
| Newton-Héron compensé | `math/functions128.hpp` | sqrt, log en convergence quadratique |
| Chaîne dépendante $K$ | GPU bench | Isoler le compute de la bandwidth |
| Bit-cast `uint32 → float` | `test_fp128_operator_automaton.cpp` | Générateur d'entrées sans biais |

# linear-regression-from-scratch
Regresion linear nga zeroja me NumPy: ekuacionet normale dhe gradient descent, të krahasuara me scikit-learn.

# Regresion linear nga zeroja

Regresion linear i implementuar vetëm me NumPy, me dy metoda: **ekuacionet normale** (Algjebër Lineare) dhe **gradient descent** (Kalkulus). Rezultatet krahasohen me scikit-learn mbi dataset-in California Housing.

## Pyetja
A mund të rindërtohet nga zeroja një model regresioni linear që jep të njëjtat rezultate si scikit-learn? Dhe çfarë mësojmë nga krahasimi i dy metodave për të gjetur koeficientët?

## Metodat

**1. Ekuacionet normale:** zgjidhja e saktë, me një hap:

θ = (XᵀX)⁻¹ Xᵀy

Në kod zgjidhet sistemi (XᵀX)θ = Xᵀy me `np.linalg.solve`, në vend të llogaritjes së inversit, sepse është më i shpejtë dhe numerikisht më i qëndrueshëm.

**2. Gradient descent:** zgjidhja iterative, duke lëvizur në drejtim të kundërt me derivatin e gabimit:

θ ← θ − α · ∇MSE(θ),  ku  ∇MSE = (2/n) · Xᵀ(Xθ − y)

**Hapat e tjerë nga zeroja:** ndarja trajnim/testim (80/20), standardizimi i treguesve dhe metrikat (MSE, RMSE, MAE, R²).

## Të dhënat
[California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html): 20,640 zona të Kalifornisë (regjistrimi i vitit 1990), me 8 tregues (të ardhurat mesatare, mosha e ndërtesave, dhomat, popullsia, vendndodhja etj.). Vlera që parashikohet është vlera mesatare e banesave, në njësi prej 100,000 $.

## Rezultatet

| Modeli | RMSE | MAE | R² | Koha e trajnimit |
|---|---:|---:|---:|---:|
| Ekuacionet normale | 0.7315 | 0.5294 | 0.5879 | 1.1 ms |
| Gradient descent (α = 0.1, 1000 hapa) | 0.7315 | 0.5294 | 0.5879 | 118.7 ms |
| scikit-learn | 0.7315 | 0.5294 | 0.5879 | 10.1 ms |

Diferenca maksimale e koeficientëve me scikit-learn:
- Ekuacionet normale: **2.83 × 10⁻¹³** (identike, me përjashtim të rrumbullakimeve numerike)
- Gradient descent: **2.37 × 10⁻⁵**

### Learning rate dhe konvergjenca

![Learning rate](images/learning_rates.png)

- **α = 0.01** konvergjon, por ngadalë.
- **α = 0.1** arrin minimumin brenda rreth 30 hapave.
- **α = 0.5** fillimisht zbret shpejt, por pas rreth 100 hapave **divergjon**. Gradient descent është i qëndrueshëm vetëm kur α < 2/λ_max, ku λ_max është vlera vetjake më e madhe e (2/n)XᵀX. Korrelacioni i fortë mes `AveRooms` dhe `AveBedrms` e rrit λ_max. Gabimi në atë drejtim rritet pak në çdo hap dhe i duhen rreth 100 iteracione për të dominuar.

### Parashikimet

![Parashikimet](images/predictions.png)

Modeli e kap tendencën e përgjithshme (R² = 0.59), por ka dy kufizime të dukshme:
- Vlerat në dataset janë **kufizuar në 500,000 $** (vija vertikale te 5), ndërsa modeli linear parashikon edhe mbi këtë kufi.
- Për banesat me vlerë të ulët, modeli **mbivlerëson**, shenjë që marrëdhënia nuk është plotësisht lineare.

### Koeficientët

![Koeficientët](images/coefficients.png)

- **Të ardhurat (MedInc)** dhe **vendndodhja (Latitude, Longitude)** kanë ndikimin më të madh.
- **AveRooms (−0.29)** dhe **AveBedrms (+0.33)** kanë shenja të kundërta, edhe pse intuitivisht të dyja duhet të rrisin vlerën. Ky është efekti i **multikolinearitetit**: të dy treguesit janë shumë të lidhur, ndaj koeficientët e tyre nuk interpretohen veçmas.

## Përfundime
1. Implementimi nga zeroja jep të njëjtat rezultate si scikit-learn, me diferencë 10⁻¹³.
2. Me pak tregues, ekuacionet normale janë rreth 100 herë më të shpejta se gradient descent. Me shumë tregues situata përmbyset, sepse zgjidhja e sistemit kërkon rreth p³ veprime. Për këtë arsye rrjetet neurale trajnohen me gradient descent.
3. Zgjedhja e learning rate varet nga struktura e të dhënave: treguesit e korreluar e ulin kufirin e qëndrueshmërisë.

## Hapat e mëtejshëm
- **Regresioni Ridge**, θ = (XᵀX + λI)⁻¹Xᵀy, për të trajtuar multikolinearitetin
- Tregues polinomialë për marrëdhëniet jolineare

## Si ta ekzekutosh

```bash
git clone https://github.com/hertikurti/linear-regression-from-scratch.git
cd linear-regression-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Struktura
```
├── linear_regression.py   # modeli, standardizimi, ndarja dhe metrikat (vetëm NumPy)
├── main.py                # eksperimenti: trajnimi, krahasimi dhe grafikët
├── requirements.txt
└── images/                # grafikët
```

## Teknologjitë
Python · NumPy · Matplotlib · scikit-learn (vetëm për të dhënat dhe krahasimin)
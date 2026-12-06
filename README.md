# AmbuLink — Test PFE 2026-2027 (ING-03)

**Projet :** Prévision de la demande d'urgences et positionnement de la flotte  
**Candidat :** Bilel Brini  
**Objet du mail :** `Test PFE – ING-03 – Bilel Brini`

---

## 1. C'est quoi ce projet ?

L'objectif est d'aider un gestionnaire d'ambulances à **prévoir combien d'appels il y aura la semaine prochaine dans chaque quartier** (`Centre`, `Nord`, `Sud`, `Périphérie`), afin de placer les ambulances à l'avance aux bons endroits.

---

## 2. Contenu du dossier

| Fichier | À quoi il sert ? |
|---|---|
| `prevision_flotte.py` | Le programme Python complet (crée les données fictives, entraîne le modèle, calcule les prévisions et dessine le graphique) |
| `missions_3mois.csv` | Le fichier de données généré : **1 276 missions fictives** sur 3 mois (colonnes `date`, `heure`, `zone`) |
| `prevision_missions.png` | Le graphique généré automatiquement (courbes des 13 semaines + prévision pour la semaine 14) |
| `requirements.txt` | Les bibliothèques Python nécessaires |
| `README.md` | Ce guide explicatif |

---

## 3. Comment fonctionne le programme étape par étape ?

1. **On génère 3 mois de missions fictives (`missions_3mois.csv`) :**
   - 91 jours (13 semaines), du 7 septembre au 6 décembre 2026.
   - 4 zones avec des niveaux d'activité différents : `Centre` (très actif), `Nord` et `Sud` (moyens), `Périphérie` (calme, peu d'appels).
   - Moins d'appels le week-end que la semaine, et des pics le matin (8h–10h) et en fin de journée (17h–20h).

2. **On compte les missions par jour et par zone :**
   - On regroupe les lignes du CSV pour savoir combien de missions ont eu lieu chaque jour dans chaque zone (y compris les jours à `0` mission dans la zone calme).

3. **On vérifie le modèle sur la semaine 13 (test) :**
   - On apprend sur les 12 premières semaines et on teste sur la semaine 13.
   - On compare notre modèle face à une méthode très simple (faire juste la moyenne des semaines passées).

4. **On prédit la semaine suivante (semaine 14) et on place les ambulances :**
   - On ré-entraîne le modèle sur les 13 semaines complètes pour prédire la semaine 14 par zone.
   - On répartit ensuite une flotte de 6 ambulances selon la demande prévue (avec au moins 1 ambulance dans chaque zone).

---

## 4. Pourquoi avoir choisi cette méthode ?

- **Choix du modèle (Régression de Poisson) :** On cherche à prédire un **nombre de missions** (0, 1, 2, 3...). La régression de Poisson est spécialement conçue pour compter des événements : contrairement à une simple droite (régression linéaire), elle **ne prédit jamais de nombre négatif** et reste fiable même dans les zones calmes avec peu de données (`Périphérie`).
- **Variables simples utilisées :** le nom de la `zone`, le `jour de la semaine`, si c'est le `week-end`, et le numéro de la `semaine` (pour suivre l'évolution).
- **Validation :** sur la semaine test (S13), l'erreur moyenne est de **3,89 missions par zone** contre **4,02** pour une simple moyenne historique.
- **Limites & suites possibles :** ces données sont fictives ; en conditions réelles, on ajouterait la météo, les jours fériés, un découpage **heure par heure** et un algorithme d'optimisation (**OR-Tools**) pour placer les ambulances au plus près des zones à risque.

---

## 5. Résultats obtenus

| Zone | Moyenne historique / sem. | Réel (Semaine 13) | Prévision (Semaine 14) | Ambulances conseillées (sur 6) |
|---|---:|---:|---:|---:|
| **Centre** | 41,8 | 49 | **43,4 missions** | **2 ambulances** |
| **Nord** | 25,4 | 27 | **26,9 missions** | **2 ambulances** |
| **Sud** | 21,8 | 28 | **23,7 missions** | **1 ambulance** |
| **Périphérie** | 8,0 | 9 | **10,9 missions** | **1 ambulance** |

### Graphique généré

![Prévision des missions par zone](prevision_missions.png)

---

## 6. Comment lancer le projet sur votre ordinateur ?

1. Installer les bibliothèques nécessaires :
   ```bash
   pip install -r requirements.txt
   ```
2. Lancer le script depuis le dossier `ING3` :
   ```bash
   python prevision_flotte.py
   ```
   Les fichiers `missions_3mois.csv` et `prevision_missions.png` sont créés automatiquement et les résultats s'affichent dans le terminal.

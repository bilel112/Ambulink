from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DOSSIER_COURANT = Path(__file__).resolve().parent
FICHIER_CSV = DOSSIER_COURANT / "missions_3mois.csv"
FICHIER_GRAPHIQUE = DOSSIER_COURANT / "prevision_missions.png"


# ============================================================
# 1. GÉNÉRER 3 MOIS DE MISSIONS FICTIVES (date, heure, zone)
# ============================================================

def generer_missions_csv(nb_semaines=13, graine=42):
    """Crée un fichier CSV réaliste de 3 mois (91 jours) de missions fictives.
    Colonnes : date, heure, zone.
    """
    rng = np.random.default_rng(graine)
    date_debut = datetime(2026, 9, 7)  # Lundi (13 semaines jusqu'au 6 déc. 2026)

    # Demande moyenne par jour selon la zone (Périphérie volontairement calme = sparse data)
    zones_config = {
        "Centre": 6.2,
        "Nord": 3.8,
        "Sud": 2.9,
        "Périphérie": 1.1,
    }

    # Probabilité selon l'heure de la journée (pics le matin 8h-10h et le soir 17h-20h)
    poids_heures = np.array([
        0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 1.0, 1.8, 2.5, 2.4, 2.0, 1.8,
        1.7, 1.6, 1.7, 1.9, 2.2, 2.7, 2.8, 2.4, 1.8, 1.3, 0.9, 0.6
    ])
    poids_heures = poids_heures / poids_heures.sum()

    lignes = []
    for jour_idx in range(nb_semaines * 7):
        date_jour = date_debut + timedelta(days=jour_idx)
        num_semaine = jour_idx // 7
        est_weekend = date_jour.weekday() >= 5

        # Légère hausse progressive d'activité (+15% sur 3 mois) et baisse le week-end
        facteur_tendance = 1.0 + 0.012 * num_semaine
        facteur_jour = 0.85 if est_weekend else 1.05

        for zone, base_jour in zones_config.items():
            moyenne_attendue = base_jour * facteur_tendance * facteur_jour
            nb_missions = rng.poisson(moyenne_attendue)

            for _ in range(nb_missions):
                heure = int(rng.choice(24, p=poids_heures))
                minute = int(rng.integers(0, 60))
                lignes.append({
                    "date": date_jour.strftime("%Y-%m-%d"),
                    "heure": f"{heure:02d}:{minute:02d}",
                    "zone": zone,
                })

    df = pd.DataFrame(lignes).sort_values(["date", "heure"]).reset_index(drop=True)
    df.to_csv(FICHIER_CSV, index=False, encoding="utf-8")
    return df


# ============================================================
# 2. PRÉPARER LES DONNÉES PAR JOUR ET PAR ZONE
# ============================================================

def preparer_tableau_journalier(df_missions):
    """Transforme la liste des missions en un tableau complet (chaque jour x chaque zone),
    y compris les jours à 0 mission (important pour les zones calmes).
    """
    df = df_missions.copy()
    df["date"] = pd.to_datetime(df["date"])

    toutes_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    toutes_zones = sorted(df["zone"].unique())

    grille = pd.MultiIndex.from_product(
        [toutes_dates, toutes_zones], names=["date", "zone"]
    ).to_frame(index=False)

    comptages = df.groupby(["date", "zone"]).size().reset_index(name="nb_missions")
    table = grille.merge(comptages, on=["date", "zone"], how="left")
    table["nb_missions"] = table["nb_missions"].fillna(0).astype(int)

    date_min = table["date"].min()
    table["semaine"] = ((table["date"] - date_min).dt.days // 7) + 1
    table["jour_semaine"] = table["date"].dt.weekday
    table["est_weekend"] = (table["jour_semaine"] >= 5).astype(int)
    return table


# ============================================================
# 3. MODÈLE DE PRÉVISION : RÉGRESSION DE POISSON vs BASELINE
# ============================================================

def construire_modele():
    """Régression de Poisson : adaptée aux données de comptage (0, 1, 2... missions)."""
    preprocesseur = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["zone", "jour_semaine"]),
        ("num", "passthrough", ["semaine", "est_weekend"]),
    ])
    return Pipeline([
        ("prep", preprocesseur),
        ("reg", PoissonRegressor(alpha=0.1, max_iter=500)),
    ])


def evaluer_et_predire(table):
    """1) Évalue le modèle sur la semaine 13 (test) face à une baseline simple.
       2) Ré-entraîne sur les 13 semaines pour prédire la semaine 14 par zone.
    """
    derniere_semaine = int(table["semaine"].max())
    train = table[table["semaine"] < derniere_semaine]
    test = table[table["semaine"] == derniere_semaine].copy()

    # Entraînement sur semaines 1..12 et test sur semaine 13
    modele = construire_modele()
    colonnes_x = ["zone", "jour_semaine", "semaine", "est_weekend"]
    modele.fit(train[colonnes_x], train["nb_missions"])
    test["pred_poisson"] = modele.predict(test[colonnes_x])

    # Agrégation hebdomadaire sur la semaine 13 (réel vs modèle vs baseline moyenne)
    reel_s13 = test.groupby("zone")["nb_missions"].sum()
    pred_s13 = test.groupby("zone")["pred_poisson"].sum()
    baseline_s13 = (
        train.groupby(["semaine", "zone"])["nb_missions"]
        .sum()
        .groupby("zone")
        .mean()
    )

    mae_baseline = mean_absolute_error(reel_s13, baseline_s13)
    mae_modele = mean_absolute_error(reel_s13, pred_s13)

    # Ré-entraînement sur toutes les données (semaines 1..13) pour prédire la semaine 14
    modele_final = construire_modele()
    modele_final.fit(table[colonnes_x], table["nb_missions"])

    date_s14_debut = table["date"].max() + timedelta(days=1)
    dates_s14 = [date_s14_debut + timedelta(days=i) for i in range(7)]
    zones = sorted(table["zone"].unique())

    futur = pd.DataFrame([
        {
            "date": d,
            "zone": z,
            "semaine": derniere_semaine + 1,
            "jour_semaine": d.weekday(),
            "est_weekend": int(d.weekday() >= 5),
        }
        for d in dates_s14
        for z in zones
    ])
    futur["pred_missions"] = modele_final.predict(futur[colonnes_x])

    prev_s14 = futur.groupby("zone")["pred_missions"].sum().round(1)
    return reel_s13, baseline_s13, pred_s13, mae_baseline, mae_modele, prev_s14


# ============================================================
# 4. RECOMMANDATION DE FLOTTE & GRAPHIQUE CLAIR
# ============================================================

def recommander_ambulances(prev_s14, total_ambulances=6):
    """Répartit les ambulances proportionnellement à la demande prédite (minimum 1 par zone)."""
    zones = list(prev_s14.index)
    allocation = {z: 1 for z in zones}
    restantes = total_ambulances - len(zones)

    # Distribuer les ambulances restantes aux zones les plus chargées
    demande_par_amb = {z: float(prev_s14[z]) for z in zones}
    for _ in range(max(0, restantes)):
        zone_prioritaire = max(zones, key=lambda z: demande_par_amb[z] / allocation[z])
        allocation[zone_prioritaire] += 1
    return allocation


def tracer_graphique(table, prev_s14, allocation):
    histo_hebdo = (
        table.groupby(["semaine", "zone"])["nb_missions"]
        .sum()
        .unstack("zone")
    )

    couleurs = {
        "Centre": "#D90429",
        "Nord": "#1D3557",
        "Sud": "#2A9D8F",
        "Périphérie": "#F77F00",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # --- Panneau gauche : Historique 13 semaines + prévision semaine 14 ---
    ax1 = axes[0]
    semaines = histo_hebdo.index.to_numpy()
    semaine_suivante = int(semaines[-1]) + 1

    for zone in ["Centre", "Nord", "Sud", "Périphérie"]:
        c = couleurs[zone]
        valeurs = histo_hebdo[zone].to_numpy()
        ax1.plot(semaines, valeurs, marker="o", linewidth=2, color=c, label=zone)
        # Relier la semaine 13 à la prédiction semaine 14 en pointillés
        ax1.plot(
            [semaines[-1], semaine_suivante],
            [valeurs[-1], prev_s14[zone]],
            linestyle="--",
            linewidth=2,
            color=c,
        )
        ax1.scatter(
            [semaine_suivante],
            [prev_s14[zone]],
            marker="D",
            s=80,
            color=c,
            edgecolors="black",
            zorder=5,
        )

    ax1.axvline(semaine_suivante - 0.5, color="#6C757D", linestyle=":", linewidth=1.3)
    ax1.text(semaine_suivante, ax1.get_ylim()[1] * 0.94, "Prévision\nS14", ha="center", fontsize=8.5, color="#495057")
    ax1.set_xticks(list(semaines) + [semaine_suivante])
    ax1.set_xlabel("Semaine")
    ax1.set_ylabel("Nombre de missions")
    ax1.set_title("Historique (3 mois) et prévision de la semaine suivante", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(frameon=True)

    # --- Panneau droit : Prévision S14 + positionnement conseillé ---
    ax2 = axes[1]
    zones_ordre = ["Centre", "Nord", "Sud", "Périphérie"]
    vals_s14 = [float(prev_s14[z]) for z in zones_ordre]
    cols_s14 = [couleurs[z] for z in zones_ordre]

    barres = ax2.bar(zones_ordre, vals_s14, color=cols_s14, width=0.55)
    for barre, zone in zip(barres, zones_ordre):
        h = barre.get_height()
        nb_amb = allocation[zone]
        ax2.text(
            barre.get_x() + barre.get_width() / 2,
            h + 1.0,
            f"{h:.1f} missions\n({nb_amb} amb.)",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax2.set_ylim(0, max(vals_s14) * 1.24)
    ax2.set_ylabel("Missions prédites (Semaine 14)")
    ax2.set_title("Prévision par zone et ambulances à pré-positionner (flotte = 6)", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FICHIER_GRAPHIQUE, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df_missions = generer_missions_csv()
    table = preparer_tableau_journalier(df_missions)
    reel_s13, base_s13, pred_s13, mae_base, mae_mod, prev_s14 = evaluer_et_predire(table)
    allocation = recommander_ambulances(prev_s14, total_ambulances=6)
    tracer_graphique(table, prev_s14, allocation)

    print("=" * 68)
    print("AmbuLink ING-03 | Analyse prédictive et positionnement de la flotte")
    print("=" * 68)
    print(f"CSV généré : {FICHIER_CSV.name} ({len(df_missions)} missions sur 3 mois)")
    print(f"Erreur moyenne (MAE) sur semaine test (S13) :")
    print(f"  - Baseline (moyenne simple)  : {mae_base:.2f} missions/zone")
    print(f"  - Modèle Régression Poisson  : {mae_mod:.2f} missions/zone")
    print("-" * 68)
    print(f"{'Zone':<12} {'Moy. histo':>12} {'Réel S13':>10} {'Prédit S14':>12} {'Flotte conseillée':>18}")
    print("-" * 68)
    for zone in ["Centre", "Nord", "Sud", "Périphérie"]:
        print(
            f"{zone:<12} {base_s13[zone]:>12.1f} {reel_s13[zone]:>10d} "
            f"{prev_s14[zone]:>12.1f} {allocation[zone]:>14d} amb."
        )
    print("-" * 68)
    print(f"Graphique sauvegardé dans : {FICHIER_GRAPHIQUE.name}")

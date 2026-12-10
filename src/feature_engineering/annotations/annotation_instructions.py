"""Instruction destinée à l'IA qui présaisira les lots, sans règle de triage implicite."""

FRENCH_ANNOTATION_INSTRUCTION = """
Consulte intégralement la grille FRENCH fournie avec le lot, avant d'annoter.
Le fichier historique grille_french_1_2.pdf affiche « V1.1 Juin 2018 » dans son
pied de page ; ne déduis pas sa version du nom du fichier. Cite la grille fournie.
Analyse chaque enregistrement brut individuellement. Les options de QCM, réponses
correctes et réponses chosen/rejected ne sont pas des observations du patient.
N'invente aucun symptôme, constante, diagnostic ou fait manquant. Distingue signes
actuels, négations, antécédents, hypothèses et chronologie. Si aucune décision de
triage n'est applicable ou suffisamment justifiable, utilise niveau_french: null
et explique pourquoi (question de connaissance, description insuffisante, etc.).
Sinon conserve le niveau exact de la grille : 1, 2, 3A, 3B, 4 ou 5, en texte.
La justification doit citer les observations présentes ; reference_grille doit
identifier la rubrique et le critère précis, sans fabriquer de référence.
Retourne une ligne JSON par enregistrement examiné avec uniquement les champs
dataset, arborescence, source_id, occurrence, empreinte_contenu, statut, niveau_french,
justification, reference_grille, commentaire_revue. Recopie l'identité et
l'empreinte fournies. statut vaut toujours "ia", commentaire_revue vaut "".
N'ajoute ni annotable ni niveau_urgence. Une analyse IA n'est pas une validation
humaine. Ne produis pas de recommandation thérapeutique ni de cible SFT fictive.
""".strip()

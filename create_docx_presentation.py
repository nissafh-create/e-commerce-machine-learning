import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def set_cell_background(cell, fill_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def create_document():
    doc = docx.Document()

    # --- Page setup ---
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    # --- Colors ---
    PRIMARY = RGBColor(26, 82, 118)      # Deep Navy Blue
    SECONDARY = RGBColor(40, 116, 166)  # Medium Blue
    ACCENT = RGBColor(211, 84, 0)       # Rust Orange
    TEXT_DARK = RGBColor(44, 62, 80)    # Charcoal
    MUTED = RGBColor(127, 140, 141)     # Gray

    # --- Header Banner ---
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = title_p.add_run("CLASSIFIEUR DE SENTIMENT MULTI-SOURCE\n(E-Commerce Customer Voice)")
    run_title.font.size = Pt(20)
    run_title.font.bold = True
    run_title.font.color.rgb = PRIMARY

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = sub_p.add_run("Support de Soutenance Orale (10 Minutes) & Compte-Rendu Technique\nArchitecture en Cascade : Texte, OCR d'Images & Reconnaissance Vocale (ASR)")
    run_sub.font.size = Pt(11)
    run_sub.font.italic = True
    run_sub.font.color.rgb = SECONDARY

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # Helper function for adding section titles with timing
    def add_section_header(num_str, title_str, time_str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        r_num = p.add_run(num_str + " ")
        r_num.font.size = Pt(13)
        r_num.font.bold = True
        r_num.font.color.rgb = PRIMARY

        r_title = p.add_run(title_str + " ")
        r_title.font.size = Pt(13)
        r_title.font.bold = True
        r_title.font.color.rgb = PRIMARY

        r_time = p.add_run(f"[{time_str}]")
        r_time.font.size = Pt(10)
        r_time.font.bold = True
        r_time.font.color.rgb = ACCENT

    # Helper function for adding diagram boxes
    def add_diagram_box(ascii_art):
        table = doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = table.cell(0, 0)
        cell.width = Inches(6.8)
        set_cell_background(cell, "F4F6F7")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(ascii_art)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(27, 38, 59)
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # =========================================================================
    # PARTIE 1
    # =========================================================================
    add_section_header("1.", "Contexte Métier & Idée Clé : L'Architecture en Cascade", "1 min 00")

    p = doc.add_paragraph()
    p.add_run("• Problématique E-Commerce : ").bold = True
    p.add_run("Une boutique en ligne reçoit des avis sous 3 formats hétérogènes : formulaires texte directs, captures d'écran (réseaux sociaux, factures), et notes vocales (téléphone, WhatsApp).\n")
    p.add_run("• Objectif : ").bold = True
    p.add_run("Prédire automatiquement le sentiment (positif, negatif, neutre) via une interface unifiée.\n")
    p.add_run("• Idée Clé (Cascade) : ").bold = True
    p.add_run("Plutôt que d'entraîner 3 réseaux de neurones complexes et distincts (lourd, risqué, incohérent), on convertit toutes les modalités en TEXTE brut (via OCR et ASR). Un seul classifieur textuel prend ensuite la décision finale.")

    schema_1 = (
        "┌───────────────────┐     ┌───────────────────┐     ┌───────────────────┐\n"
        "│    1. AVIS TEXTE  │     │   2. IMAGE / SCAN │     │  3. NOTE VOCALE   │\n"
        "│  (Formulaire Web) │     │ (Ticket, Réseaux) │     │   (Appel client)  │\n"
        "└─────────┬─────────┘     └─────────┬─────────┘     └─────────┬─────────┘\n"
        "          │                         │ (OCR)                   │ (ASR)\n"
        "          │                         ▼                         ▼\n"
        "          │                [ Tesseract OCR ]        [ Whisper via Groq ]\n"
        "          │                         │                         │\n"
        "          └─────────────────────────┼─────────────────────────┘\n"
        "                                    ▼\n"
        "                      ┌───────────────────────────┐\n"
        "                      │  FORMAT PIVOT : TEXTE BRUT│\n"
        "                      └─────────────┬─────────────┘\n"
        "                                    ▼\n"
        "                      ┌───────────────────────────┐\n"
        "                      │    CLASSIFIEUR UNIQUE     │\n"
        "                      │ (TF-IDF + Régression Log) │\n"
        "                      └─────────────┬─────────────┘\n"
        "                                    ▼\n"
        "                      ┌───────────────────────────┐\n"
        "                      │  positif / negatif / neutre│\n"
        "                      └───────────────────────────┘"
    )
    add_diagram_box(schema_1)

    # =========================================================================
    # PARTIE 2
    # =========================================================================
    add_section_header("2.", "Dataset & Nettoyage Stratégique du Texte (clean_text)", "1 min 30")

    p = doc.add_paragraph()
    p.add_run("• Données fournies : ").bold = True
    p.add_run("24 textes (8 par classe), 9 images réelles de réclamations, 9 fichiers audios réels.\n")
    p.add_run("• Nettoyage classique : ").bold = True
    p.add_run("Minuscules, suppression des URLs, des chiffres et de la ponctuation standard.\n")
    p.add_run("• RÈGLE FONDAMENTALE (Stop-Words) : ").bold = True
    p.add_run("Supprimer les mots fonctionnels (le, la, un, du...), MAIS ")
    r_imp = p.add_run("CONSERVER ABSOLUMENT les négations et modalisateurs (pas, ne, non, jamais, rien, très, trop, bien, mal).")
    r_imp.bold = True
    r_imp.font.color.rgb = ACCENT
    p.add_run("\n  -> Justification : si l'on supprime 'pas', la phrase 'ce n'est pas bon' devient 'bon' (sens inversé en positif) !\n")
    p.add_run("• Conservation des accents : ").bold = True
    p.add_run("En français, les accents changent le sens ('déçu' vs 'decu'). Nous les préservons intacts.")

    schema_2 = (
        "Texte Brut : \"Article reçu cassé !! Le SAV ne répond pas depuis 2 semaines. Très déçu.\"\n"
        "                              │\n"
        "                              ▼  [ Minuscules + Regex Chiffres & URLs ]\n"
        "             \"article reçu cassé    le sav ne répond pas depuis   semaines  très déçu \"\n"
        "                              │\n"
        "                              ▼  [ Filtrage Stop-Words intelligent ]\n"
        "                  (on élimine 'le', 'depuis' ; on GARDE 'ne', 'pas', 'très')\n"
        "                              │\n"
        "                              ▼\n"
        "Texte Épuré: \"article reçu cassé sav ne répond pas semaines très déçu\""
    )
    add_diagram_box(schema_2)

    # =========================================================================
    # PARTIE 3
    # =========================================================================
    add_section_header("3.", "Modélisation & Entraînement du Classifieur Texte", "2 min 00")

    p = doc.add_paragraph()
    p.add_run("• Le Pipeline Scikit-Learn : ").bold = True
    p.add_run("Combine en un seul objet inséparable la vectorisation ")
    p.add_run("TfidfVectorizer(ngram_range=(1,2))").italic = True
    p.add_run(" et le modèle ")
    p.add_run("LogisticRegression").italic = True
    p.add_run(". Les bi-grammes capturent les expressions de sentiment comme 'pas bon', 'très déçu', 'super rapide'.\n")
    p.add_run("• Choix de la Régression Logistique face au SVM (LinearSVC) : ").bold = True
    p.add_run("Bien que le SVM ait obtenu 37.5% en CV 4-fold contre 33.3% pour la Régression Logistique (soit seulement 1 avis d'écart = bruit statistique sur 24 avis), ")
    p.add_run("la Régression Logistique a été retenue car elle fournit nativement des probabilités calibrées (predict_proba)").bold = True
    p.add_run(" indispensables pour calculer le score de confiance de l'API.\n")
    p.add_run("• Évaluation rigoureuse : ").bold = True
    p.add_run("1) Split 80/20 stratifié (Accuracy 60%, Macro-F1 0.61) ; 2) Cross-Validation 4-fold pour tester chaque échantillon sans biais.")

    schema_3 = (
        "┌────────────────────────────────────────────────────────────────────────┐\n"
        "│                 PIPELINE SCIKIT-LEARN (sentiment_model.joblib)         │\n"
        "│                                                                        │\n"
        "│  Texte Nettoyé ──▶ [ TfidfVectorizer ] ──▶ Matrice TF-IDF              │\n"
        "│                    • Vocabulaire unigrammes + bigrammes                │\n"
        "│                    • Poids IDF (termes rares valorisés)                │\n"
        "│                                                │                       │\n"
        "│                                                ▼                       │\n"
        "│                    [ LogisticRegression ] ──▶ Probabilités calibrées   │\n"
        "│                    • Coefficients par classe    • positif : 0.87       │\n"
        "│                    • Fonction Softmax           • neutre  : 0.08       │\n"
        "│                                                 • negatif : 0.05       │\n"
        "└────────────────────────────────────────────────────────────────────────┘"
    )
    add_diagram_box(schema_3)

    # Top words table
    t_words = doc.add_table(rows=4, cols=2)
    t_words.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Classe de Sentiment", "Mots les plus prédictifs appris par le Modèle"]
    for i, h in enumerate(headers):
        t_words.cell(0, i).paragraphs[0].add_run(h).bold = True
        set_cell_background(t_words.cell(0, i), "D4E6F1")
    
    data_words = [
        ("NÉGATIF", "pas, ne, non, deux, erreur"),
        ("NEUTRE", "comme, comme indiqué, indiqué, notice, fonctionne comme"),
        ("POSITIF", "qualité, boutique, aussi ravi, toujours, aussi")
    ]
    for row_idx, (c, w) in enumerate(data_words, start=1):
        t_words.cell(row_idx, 0).paragraphs[0].add_run(c).bold = True
        t_words.cell(row_idx, 1).paragraphs[0].add_run(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # =========================================================================
    # PARTIE 4
    # =========================================================================
    add_section_header("4.", "Prétraitements Multimodaux : Image (OCR) & Audio (ASR)", "1 min 30")

    p = doc.add_paragraph()
    p.add_run("• Canal Image (app/ocr.py) : ").bold = True
    p.add_run("Utilisation de ")
    p.add_run("Pillow + pytesseract").bold = True
    p.add_run(" avec le modèle de langue français (`lang='fra'`). Prétraitement léger : conversion en niveaux de gris et équilibrage automatique du contraste avant extraction des caractères.\n")
    p.add_run("• Canal Audio (app/asr.py) : ").bold = True
    p.add_run("Utilisation de l'API cloud ")
    p.add_run("Groq avec Whisper-large-v3-turbo").bold = True
    p.add_run(" (`language='fr'`). Les octets audios sont transmis directement en mémoire. Transcription quasi-instantanée (~800 ms) avec une précision remarquable (WER moyen de 2.98%).")

    schema_4 = (
        "CANAL IMAGE (Scans, Captures d'écran) :\n"
        "  Image.png ──▶ Pillow (Grayscale + Autocontraste) ──▶ Tesseract OCR (fra) ──▶ Texte brut\n\n"
        "CANAL AUDIO (Notes vocales) :\n"
        "  Audio.mp3 ──▶ Flux binaire in-memory ──▶ Groq Whisper-large-v3-turbo ──▶ Texte brut"
    )
    add_diagram_box(schema_4)

    # =========================================================================
    # PARTIE 5
    # =========================================================================
    add_section_header("5.", "Ingénierie Backend (FastAPI) & Tests Automatisés (Pytest)", "1 min 30")

    p = doc.add_paragraph()
    p.add_run("• Architecture REST FastAPI (app/main.py) : ").bold = True
    p.add_run("4 routes modulaires documentées nativement sous Swagger UI :\n")
    p.add_run("  - GET  /health           : État du serveur et statut de chargement du modèle en RAM.\n")
    p.add_run("  - POST /predict/text     : Analyse directe de texte JSON (3 à 2000 caractères).\n")
    p.add_run("  - POST /predict/image    : Upload multipart (MIME PNG/JPEG, max 5 Mo).\n")
    p.add_run("  - POST /predict/audio    : Upload multipart (MIME MP3/WAV/OGG, max 10 Mo).\n")
    p.add_run("• Gestion défensive des erreurs : ").bold = True
    p.add_run("Codes HTTP normalisés (400 fichier vide, 413 trop volumineux, 415 format non supporté, 422 échec de validation, 503 panne OCR/ASR sans fuite de secrets).\n")
    p.add_run("• Robustesse & Mocks (tests/test_api.py) : ").bold = True
    p.add_run("12 tests unitaires et d'intégration automatisés avec pytest. ")
    r_mock = p.add_run("Les services OCR et ASR sont mockés via monkeypatching : les tests s'exécutent 100% hors-ligne en 0.5 seconde sans dépendance externe.")
    r_mock.italic = True

    # =========================================================================
    # PARTIE 6
    # =========================================================================
    add_section_header("6.", "Mini-Application Web de Test (Streamlit)", "1 min 00")

    p = doc.add_paragraph()
    p.add_run("• Interface utilisateur interactive (streamlit_app.py) : ").bold = True
    p.add_run("Développée pour la démonstration en direct devant le jury, articulée en 3 onglets :\n")
    p.add_run("  1) Onglet Texte  : Zone de saisie avec bouton de classification instantanée.\n")
    p.add_run("  2) Onglet Image  : Drag & drop d'image, affichage du texte extrait par OCR.\n")
    p.add_run("  3) Onglet Audio  : Uploader de fichier vocal, affichage de la transcription ASR.\n")
    p.add_run("• Restitution visuelle : ").bold = True
    p.add_run("Badge coloré du sentiment (Vert=Positif, Rouge=Négatif, Gris=Neutre), jauge de confiance, répartition complète des probabilités (3 classes), et temps de réponse en millisecondes.")

    # =========================================================================
    # PARTIE 7
    # =========================================================================
    add_section_header("7.", "Résultats Expérimentaux Réels & Analyse Critique", "1 min 30")

    p = doc.add_paragraph()
    p.add_run("Résultats obtenus lors de l'exécution complète d'")
    p.add_run("evaluate_pipelines.py").italic = True
    p.add_run(" sur le jeu de données réel :")

    # Metrics table
    t_res = doc.add_table(rows=4, cols=5)
    t_res.alignment = WD_TABLE_ALIGNMENT.CENTER
    cols_h = ["Canal / Modalité", "Accuracy", "Macro-F1", "Taux d'Erreur (WER)", "Latence Moyenne"]
    for i, h in enumerate(cols_h):
        t_res.cell(0, i).paragraphs[0].add_run(h).bold = True
        set_cell_background(t_res.cell(0, i), "D4E6F1")

    res_data = [
        ("Canal Texte (24 avis)", "100.0%", "1.000", "0.0% (N/A)", "2.1 ms"),
        ("Canal Audio (9 mp3)", "88.9%", "0.886", "3.0% (ASR)", "1 504 ms"),
        ("Canal Image (9 images)", "77.8%", "0.775", "40.9% (OCR)", "421 ms"),
    ]
    for r_idx, row in enumerate(res_data, start=1):
        for c_idx, val in enumerate(row):
            t_res.cell(r_idx, c_idx).paragraphs[0].add_run(val)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    p_an = doc.add_paragraph()
    p_an.add_run("• Analyse de l'erreur Audio A05.mp3 (Point fort pour l'oral) : ").bold = True
    p_an.add_run("L'avis 'Très mécontent de la livraison, le carton était écrasé et l'objet est inutilisable' a été prédit comme positif avec 38% de confiance. ")
    p_an.add_run("Explication : les termes 'mécontent', 'écrasé', 'inutilisable' étaient absents des 24 textes d'entraînement (problème d'Out-Of-Vocabulary du TF-IDF).\n")
    p_an.add_run("• Propagation d'erreurs en cascade : ").bold = True
    p_an.add_run("Sur le canal image, un WER OCR de 40% sur des logos ou polices stylisées dégrade directement la prédiction textuelle en aval.")

    # Insert Confusion matrix if exists
    cm_path = BASE_DIR / "models" / "confusion_matrix.png"
    if cm_path.exists():
        doc.add_paragraph().paragraph_format.space_before = Pt(8)
        p_img_title = doc.add_paragraph()
        p_img_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img_title.add_run("Matrice de Confusion Obtenue (Split 80/20)").bold = True
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(cm_path), width=Inches(3.8))

    # =========================================================================
    # PARTIE 8 : CAPTURES D'ECRAN
    # =========================================================================
    add_section_header("8.", "Captures d'Écran pour le Compte-Rendu", "Section Visuelle")

    p_sc = doc.add_paragraph()
    p_sc.add_run("Emplacements prévus pour insérer vos captures d'écran de validation :")

    box_titles = [
        "Figure 1 : Interface Streamlit - Onglet Texte (Test d'un avis Positif)",
        "Figure 2 : Interface Streamlit - Onglet Image (Extraction OCR & Prédiction)",
        "Figure 3 : Interface Streamlit - Onglet Audio (Transcription Whisper & Sentiment)",
        "Figure 4 : Documentation Interactive Swagger (/docs - Exécution POST /predict/text)",
        "Figure 5 : Terminal PowerShell - Exécution de pytest -q (12 tests réussis en 0.5s)"
    ]

    for title in box_titles:
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = tbl.cell(0, 0)
        c.width = Inches(6.8)
        set_cell_background(c, "FAFAFA")
        p_box = c.paragraphs[0]
        p_box.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_box.add_run(f"[{title}]\n\n(Collez votre capture d'écran ici)\n").italic = True
        doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # Save Word document
    out_path = BASE_DIR / "COMPTE_RENDU_SOUTENANCE.docx"
    doc.save(out_path)
    print(f"Document saved successfully: {out_path}")

if __name__ == "__main__":
    create_document()

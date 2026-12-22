# StudyMind

StudyMind est une application locale de révision à partir de PDF de cours. Elle propose une interface React, une API FastAPI et un serveur MCP en stdio. Le modèle de langue et les embeddings sont servis localement par Ollama.

Fonctionnalités présentes dans le code : import et indexation de PDF textuels, questions avec citations de pages, génération et correction de quiz, suivi de maîtrise, plan de révision, et cinq outils MCP. Les PDF et les bases de données restent sur le PC de l'utilisateur.

## Prérequis

Versions observées sur la machine de développement (base recommandée pour reproduire) :

- Windows 11 x64
- Git 2.56.1
- Python 3.11.9
- Node.js 26.13.1 et npm 11.20.0
- Ollama 0.40.25

Les autres versions n'ont pas toutes été validées. Prévoir environ 10 Go libres pour les dépendances, les modèles et les données locales. Les deux modèles téléchargés occupaient environ 3,7 Go sur la machine de développement. 16 Go de RAM sont conseillés; un GPU est facultatif, mais une carte avec environ 6 Go de VRAM a été utilisée pour les mesures. Il n'existe pas de benchmark de configuration minimale; sur CPU, les générations peuvent être lentes.

## Installation depuis zéro (PowerShell)

Remplacer `PROPRIETAIRE` par le compte GitHub du propriétaire du dépôt privé, puis se placer dans sa racine :

```powershell
git clone "https://github.com/PROPRIETAIRE/studyMind.git"
Set-Location studyMind

py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm.cmd install

Copy-Item backend\.env.example backend\.env
```

Générer un secret local et remplacer `replace-with-a-generated-secret` dans `backend\.env`. Ne partagez pas cette valeur et ne la commitez jamais :

```powershell
$secret = backend\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
$envPath = (Resolve-Path backend\.env).Path
$content = [System.IO.File]::ReadAllText($envPath)
$content = $content.Replace("replace-with-a-generated-secret", $secret)
[System.IO.File]::WriteAllText($envPath, $content, [System.Text.UTF8Encoding]::new($false))
Remove-Variable secret
```

La configuration fournie utilise `LLM_PROVIDER=ollama` et `STRICT_LOCAL=1`. Les principaux paramètres se trouvent dans `backend\.env`; les valeurs Ollama par défaut sont `http://localhost:11434`, le modèle de langue `qwen3:4b-instruct-2507-q4_K_M` et le modèle d'embeddings `bge-m3`.

Télécharger les modèles puis vérifier qu'Ollama les voit :

```powershell
ollama pull bge-m3
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama list
```

## Lancement et premier usage

Dans une première fenêtre PowerShell, depuis la racine du dépôt :

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Dans une seconde fenêtre, depuis la racine :

```powershell
Set-Location studyMind
npm.cmd run dev
```

Ouvrir l'adresse affichée par Vite, normalement [http://localhost:5173](http://localhost:5173). Créer un compte dans l'écran d'inscription.

Dans **Documents**, importer un PDF dont le texte peut être sélectionné (20 Mo maximum). Les PDF scannés ne sont pas reconnus, car l'OCR n'est pas implémenté. Après l'indexation :

1. **Assistant** : choisir un cours et poser une question sur son contenu; la réponse peut inclure des références de pages.
2. **Quiz** : choisir un cours, générer un quiz, puis envoyer les réponses.
3. **Correction** : consulter la correction et les explications du quiz soumis.
4. **Plan de révision** : indiquer une date d'examen et consulter le plan calculé à partir du suivi disponible.

Ne pas lancer Uvicorn avec plusieurs workers : certaines tâches de quiz sont conservées en mémoire du processus.

## Serveur MCP et MCP Inspector

Le serveur expose les outils `search_course`, `generate_quiz`, `grade_answer`, `get_weak_topics` et `create_study_plan`. Il fournit également deux ressources de cours et trois prompts. Le transport implémenté est stdio.

Dans PowerShell, démarrer l'Inspector :

```powershell
npx.cmd -y @modelcontextprotocol/inspector
```

Dans l'interface Inspector, choisir le transport **stdio**, puis configurer :

- **Command** : chemin absolu vers `backend\.venv\Scripts\python.exe`
- **Arguments** : `-m` puis `mcp_server.server`
- **Working directory** : chemin absolu vers le dossier `backend`
- **Environment** : `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434` et, si nécessaire, `MCP_USER_ID` égal à l'identifiant d'un compte existant.

Se connecter au serveur, lister les outils et appeler `search_course` avec une question portant sur un cours déjà indexé. Les fonctions qui lisent la maîtrise ou créent un plan personnel nécessitent un `MCP_USER_ID` correspondant à un compte existant.

## Tests, build et évaluation

Les tests backend utilisent des bases temporaires. Depuis le dossier `backend` :

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow" -q
```

Construire le frontend depuis la racine :

```powershell
npm.cmd run build
```

Les résultats agrégés de deux évaluations historiques sont dans [`backend/eval/results/public_summary.md`](backend/eval/results/public_summary.md). Les jeux `backend\eval\dataset.jsonl` (54 questions) et `backend\eval\calibration.jsonl` (20 entrées) sont inclus; les cas de correction et les sorties brutes détaillées sont exclus. Un contrôle automatique a trouvé deux séquences communes de huit mots entre des réponses de référence et les deux PDF disponibles localement; aucune séquence de dix mots ou plus n'a été détectée. Trois des cinq PDF cités n'étaient pas disponibles pour ce contrôle : cette vérification n'établit donc pas l'absence de toute reprise textuelle. Le propriétaire doit s'assurer que les supports et les réponses de référence peuvent être redistribués. Pour reproduire les mesures historiques, fournir les cinq PDF source (`Flutter_Cours_chap5_chap6.pdf`, `chapter4.pdf`, `chapter5.pdf`, `cours_machine_learning.pdf` et `cours_python.pdf`) et créer un index Chroma à partir de ces mêmes documents. Aucun de ces PDF n'est inclus dans le dépôt.

Exemple, depuis `backend` après avoir indexé les PDF requis :

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval --label local
```

## Dépannage

- **Ollama ne répond pas** : vérifier qu'Ollama est lancé et que `ollama list` affiche les deux modèles. Si nécessaire, démarrer Ollama depuis le menu Démarrer ou exécuter `ollama serve` dans une fenêtre dédiée.
- **Modèle absent** : relancer la commande `ollama pull` correspondante.
- **Port 8000 ou 5173 occupé** : fermer proprement l'application qui l'utilise avant de relancer StudyMind. Ne terminez pas un processus inconnu.
- **PDF scanné, vide ou illisible** : utiliser un PDF textuel non protégé; aucun OCR n'est fourni.
- **PC lent** : le modèle tourne localement et les quiz sont plus longs qu'une question simple. La vitesse dépend du processeur, du GPU et de la mémoire disponibles.

L'installation initiale et le téléchargement des modèles nécessitent Internet. Après installation, le flux par défaut utilise Ollama en local; les fichiers de cours, l'index et la base SQLite sont stockés sous `backend\data`.

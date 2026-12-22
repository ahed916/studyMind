# Résumé public des évaluations conservées

Ces chiffres sont des résultats historiques enregistrés le 21 décembre 2026. Ils décrivent deux exécutions sur le jeu publicisé de 54 questions (44 répondables et 10 hors périmètre), avec le même modèle de langue, les mêmes embeddings, un seuil de 0,58 et un top-k de 5. Ils ne constituent pas une garantie de performance sur d'autres cours ou machines.

Le jeu `backend/eval/dataset.jsonl` et le petit jeu de calibration sont inclus. Les sorties générées par question et les JSON détaillés sont omis pour éviter de publier des passages récupérés ou des réponses développées. Un contrôle automatique du jeu de 54 questions contre les deux PDF source disponibles localement a trouvé 5 réponses avec une séquence identique d'au moins 6 mots, dont 2 séquences de 8 mots; aucune séquence de 10 mots ou plus n'a été trouvée. Ces correspondances courtes peuvent être des formulations communes ou des reprises textuelles : elles ne suffisent pas à conclure qu'il s'agit d'extraits substantiels, mais le risque doit être vérifié avant redistribution. Trois des cinq PDF cités n'étaient pas disponibles pour ce contrôle; l'absence de correspondances avec ces documents n'est donc pas établie. Aucun courriel, téléphone ou chemin personnel n'a été détecté dans le jeu.

| Mesure | Recherche vectorielle seule | Recherche hybride |
|---|---:|---:|
| Recall@1 | 68,18 % (30/44) | 56,82 % (25/44) |
| Recall@3 | 84,09 % (37/44) | 84,09 % (37/44) |
| Recall@5 | 93,18 % (41/44) | 86,36 % (38/44) |
| Refus corrects | 9/10 | 9/10 |
| Faux refus | 4/44 | 4/44 |
| Fausses acceptations | 1 | 1 |
| Erreurs d'exécution | 0 | 0 |
| Latence p50 | 9 034 ms | 8 902 ms |
| Latence p95 | 10 704 ms | 10 632 ms |
| Réponses sous le seuil de 15 s | 54/54 | 54/54 |

Une autre campagne historique a mesuré des générations de quiz de 70,5 s pour 3 questions et 85,5 s pour 5 questions; une exécution de bout en bout ultérieure a mesuré 64,7 s pour 2 questions. Ces durées dépendent du matériel et ne sont pas comparables à la latence d'une question RAG seule.

Les métriques de fidélité historiques reposaient en partie sur un juge LLM local et ne remplacent pas une validation humaine. Aucun contenu de cours, extrait, nom de compte ou chemin local n'est reproduit ici.

## Test à blanc de la publication

Vérification le **21 décembre 2026** dans une copie temporaire propre contenant uniquement les fichiers candidats publiables :

- `backend\.venv\Scripts\python.exe -m pytest -m "not slow" -q` : **398 réussis, 2 ignorés, 2 désélectionnés, 0 échec**, en 66,17 s.
- `npm.cmd run build` : réussi avec Vite 6.4.6.
- Démarrage de l'API : `/health` a répondu HTTP 200; démarrage du frontend : `/` a répondu HTTP 200.

Les ports habituels 8000 et 5173 étaient déjà utilisés par des processus présents sur la machine. Le démarrage isolé a donc utilisé les ports libres 8001 et 5174, sans arrêter ces processus. Cette vérification n'a pas exécuté de question dépendant d'un index de cours.

Les deux tests ignorés sont celui qui attend l'export local optionnel `STUDYMIND_PASSAGES_JSONL` et le test réel Ollama de correction, opt-in via `RUN_OLLAMA_GRADING_TEST=1`; les deux tests désélectionnés portent le marqueur `slow`. Le rapport de test local antérieur donnait **399 réussis, 2 ignorés, 3 désélectionnés, 0 échec**. L'écart d'un test réussi vient de l'export de passages présent lors de cette ancienne exécution mais absent de la copie propre. Le résultat de 379 provenait d'une première copie qui excluait le module `test_eval_j6.py` entier parce qu'il contenait un chemin personnel codé en dur et que le jeu principal n'y figurait pas. Le chemin a été remplacé par une valeur portable, le jeu de 54 questions a été inclus, et deux stubs incomplets ont été retirés de `test_api_step1.py`.

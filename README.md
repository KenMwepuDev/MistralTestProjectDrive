# drive-analyst — agent analyste de données conversationnel

Agent construit avec le [SDK Agent de Mistral](https://docs.mistral.ai/studio/agents/getting-started/quickstart).
Vous lui donnez un lien vers un fichier CSV de votre Google Drive, puis vous lui posez vos questions
en langage naturel. Il répond avec des chiffres réels tirés de vos données.

## Fonctionnement

- **Récupération du fichier** : l'agent utilise votre connexion Google Drive
  (connector `google_drive_mcp`) pour résoudre le lien (`get_file_metadata`,
  `search_files`), télécharger le CSV (`download_file_content`) et le charger
  en mémoire de session (`load_csv`).
- **Outils fixes** : `describe_columns`, `preview_rows`, `filter_rows`,
  `aggregate_by_group`. Le modèle n'écrit jamais de code : `Builtins.none()`
  désactive les sous-agents, et l'agent n'a pas de sandbox ; seul `run_typescript`, requis par le connector Drive, orchestre les outils fixes
  (`NoSandbox`). Les outils sont appelés en accès direct (`model_access="direct"`),
  avec des schémas typés.
- **Mémoire de conversation** : le fichier et l'historique restent attachés à la
  session ; les questions de suivi n'exigent aucune réexplication. Les sessions
  d'un agent déployé sont durables (expirations : 4 h d'inactivité, 24 h de vie).

## Développement local

```bash
uv sync
uv run pytest            # tests des outils de données
uv run agents info       # valide la configuration de l'agent
echo "MISTRAL_API_KEY=..." >> .env
uv run agents chat       # chat local dans le terminal
```

## Déploiement géré sur Mistral Cloud

`mistral agents deploy` construit le projet depuis Git et héberge le worker.

Prérequis :
- le connecteur **GitHub** connecté dans [Mistral Studio](https://console.mistral.ai/build/connectors) ;
- ce projet poussé sur un dépôt GitHub ;
- une clé `MISTRAL_API_KEY` dont l'utilisateur a un rôle avec accès Workflows
  (Developer ou Workspace Contributor).

```bash
git push
mistral agents deploy
```

L'agent agit au nom de l'utilisateur de la session (connector en `run_as`
`"auto"`) : le déploiement est **hardened** par défaut — ne passez pas
`--no-hardened`.

## Interagir avec l'agent

- **Vibe Code Web** : l'URL affichée par le déploiement,
  `https://chat.mistral.ai/managed-agents/drive-analyst?...`.
- **Terminal** : `mistral agents chat drive-analyst`.
- **Programmatique** : `agents.Agent.load_from(agent_name="drive-analyst")`
  puis `agent.start_session()` / `session.run(...)` — une session par
  conversation.
- **Studio** : sessions et traces dans
  [Managed Agents](https://console.mistral.ai/build/managed-agents/sessions).

## Limites connues

- Le CSV transite par le contexte du modèle au chargement : visez des fichiers
  de quelques Mo au maximum.
- Les données chargées vivent dans le processus du worker : si celui-ci
  redémarre, l'agent vous demandera de repartir du lien Drive.
- Jointures entre fichiers, corrélations et graphiques ne font pas partie des
  outils : l'agent l'indiquera honnêtement.

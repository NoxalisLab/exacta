# Passer d'un modèle à l'autre : contrat entre l'aiguilleur, les services et les moteurs

Version 1. Ce contrat ne dit rien du modèle : ni formes, ni vocabulaire, ni format des poids. Un nouveau moteur
le respecte et entre dans la liste, sans changement ailleurs.

## Les pièces

```text
client → aiguilleur (exacta_switch.py) ─┬→ service A : frontal A + moteur A rang 0 ⇄ moteur A rang 1
                                        └→ service B : frontal B + moteur B rang 0 ⇄ moteur B rang 1
```

- Un **service** sert un seul modèle : son frontal (jetons, gabarit de conversation, analyse des réponses), son exécutable, ses deux rangs.
  Les services sont tous démarrés. Un seul tient des poids.
- L'**aiguilleur** choisit le service d'après le champ `model`, garde les demandes en file et décide des bascules. Il ne connaît ni jeton, ni CUDA.
  Il n'enregistre rien : relancé, il demande leur état aux services.
- Chaque service a son superviseur (docker ou systemd) **sur chacune des deux machines**. Il relance son rang chaque fois qu'il finit, **quel que soit le code de sortie, 0 compris** : `restart: unless-stopped` ou `Restart=always`, jamais `on-failure`. Aucun service n'en surveille un autre.

## Règle centrale : rendre la mémoire, c'est finir le processus

Un moteur ne vide pas ses caches pour se remettre en attente. Il **finit**, le système reprend tout, et un processus neuf se remet en attente.
Un moteur qui sert est donc toujours un moteur qui vient de démarrer : aucun état d'une période passée ne peut rester, quelle que soit l'architecture.

## Propriété des machines

Avant d'allouer quoi que ce soit de lourd, chaque rang prend sur sa machine un **jeton unique** : une socket Unix abstraite nommée `exacta-owner.<rang>`
(`QE_OWNER` remplace `exacta-owner` pour les essais), liée et gardée jusqu'à la fin du processus. Le noyau la rend quand le processus finit, même tué.

1. Le rang 0 prend le jeton de la tête, **puis** dit au rang 1 de prendre le sien. Cet ordre est le même pour tous les moteurs : deux moteurs lancés en même temps ne peuvent pas prendre une machine chacun et se bloquer.
2. Chaque rang attend que `MemAvailable` atteigne `QE_STANDBY_MEM_GB`. Cette valeur est obligatoire : le pic de ce rang, mesuré, caches et tampons compris.
   Le jeton prouve la fin du processus précédent, pas le retour de sa mémoire : le pilote peut finir plus tard.
3. Les deux rangs se confirment leurs machines. Rien n'est alloué avant.

- Deux moteurs ne peuvent donc pas tenir des poids en même temps, même si l'aiguilleur se trompe ou meurt.
- Jeton ou mémoire absents après `QE_STANDBY_WAIT_S` (60 s) : les deux rangs finissent, avec la raison dans le journal.
- Les sockets abstraites sont propres à un espace réseau : tous les conteneurs doivent être en réseau de l'hôte, ce que NCCL demande déjà.

## Contrat du moteur (`QE_STANDBY=1`)

Entrée et sortie standard du rang 0, une ligne par message. Le reste du protocole (`GEN`, `TOK`, `END`…) ne change pas.

`QE_STANDBY` vaut 0 ou 1. Une autre valeur, un délai illisible ou un nom de jeton trop long sont refusés au lancement, avant `STANDBY`.

| Sens | Ligne | Sens de la ligne |
|---|---|---|
| moteur → | `STANDBY 1` | Prêt à charger. Contexte, communications et image contrôlés **sur les deux rangs**. Ni poids, ni cache. Le 1 est la version du contrat |
| → moteur | `LOAD` | Prendre la machine, charger, préchauffer (avec `QE_WARMUP=2`, après `READY` et par morceaux, tant que personne ne demande rien) |
| moteur → | `READY <contexte> <séquences> …` | Il sert |
| → moteur | fin de l'entrée | Finir. En service, l'appelant attend d'abord la fin des générations : une génération en cours serait coupée |

- `src/standby.hpp` fait tout cela, sans rien savoir du modèle ni de CUDA. Un moteur l'inclut tel quel et appelle `arm()`, `connected()`, `wait()` et `serving()`, dans cet ordre.
- En attente, un moteur ne consomme presque rien : pas de boucle active sur un cœur, pas de travail GPU.
- En attente, il voit la mort de l'autre rang et finit avec un code non nul. Si son entrée se ferme, les deux rangs finissent avec 0.
- Tout échec après `LOAD` finit les **deux** rangs. Il n'y a pas de retour de « chargement » vers « attente » dans un même processus.
- Avant la connexion des deux rangs, l'attente n'est pas bornée : le superviseur de l'autre machine peut être en train de relancer son rang.
- La préparation qui suit (`QE_STANDBY_PREP_S`, 300 s) et le chargement (`QE_STANDBY_LOAD_S`, 300 s) sont bornés sur chaque rang par un fil de garde, qui voit aussi la mort de l'autre rang et celle du frontal.
- Une fin sans `READY` est un échec, quel que soit le code de sortie.
- Le rang 1 n'a pas d'entrée à lui : le rang 0 lui transmet `LOAD` par la connexion de contrôle.
- Tout ce qui peut être refusé sans la mémoire l'est **avant** `STANDBY` : image illisible, version, formes, options, tailles, accord des rangs.

## Contrat du service

HTTP, en local, présent seulement avec `QE_STANDBY=1`. Même clé que le reste de l'API.

`GET /switch` → `{"contract": 1, "model": nom, "state": état, "boot": identifiant du moteur, "running": demandes en cours, "error": dernière erreur ou null, "slots": séquences, "queue_max": demandes admises, "max_model_len": contexte}` (`slots` et `max_model_len` valent après un premier `READY`)

| État | Sens | Suite |
|---|---|---|
| `starting` | Le moteur se prépare | `standby` |
| `standby` | Il attend `LOAD` | `loading` |
| `loading` | Il charge. Au-delà de `QE_STANDBY_LOAD_S`, le frontal tue le moteur | `active`, ou `starting` après un échec |
| `active` | Il sert | `leaving` |
| `leaving` | Il finit les demandes en cours et n'en prend plus. Moteur encore là 60 s après : tué | `starting` |

`POST /switch` avec `{"do": "load" | "release", "boot": identifiant}` → 202, ou 409 si l'état ou l'identifiant n'est plus celui-là.
L'identifiant change à chaque processus moteur : un ordre en retard ne peut pas toucher le moteur suivant.
Une demande de génération hors de `active` reçoit 503. Une demande est comptée dans `running` dès son arrivée, avant tout traitement : une libération ne peut pas passer entre deux.
Un client qui ferme sa connexion annule sa génération, avec ou sans flux, en file ou en cours. Fermer seulement son côté d'écriture (`shutdown`) compte aussi comme un départ : TCP ne permet pas de distinguer les deux.
Le moteur qui finit hors de `active` est remplacé par le frontal. Celui qui meurt en servant emporte le frontal, comme sans `QE_STANDBY` : le superviseur relance les deux.

## Décisions de l'aiguilleur

Fichier JSON : liste des modèles (`name`, `aliases`, `url`) et réglages.

| Réglage | Défaut | Rôle |
|---|---:|---|
| `min_dwell_s` | 60 | Durée minimale sur un modèle, comptée depuis `active` |
| `patience_s` | 60 | Au-delà de cette durée minimale, un modèle encore occupé garde la place tant que la plus vieille demande d'un autre attend moins que cela |
| `max_wait_s` | 300 | Une demande non commencée après ce délai reçoit une erreur 503 claire, avec `Retry-After`, sauf si les machines sont déjà en route vers son modèle. Le délai repart quand ce modèle commence à servir |
| `load_max_s` | 330 | Un chargement plus long est un échec |
| `retry_s` | 60 | Un modèle qui n'a pas chargé est refusé pendant ce délai, doublé à chaque échec, 900 s au plus |
| `queue_max` | 64 | Demandes en file par modèle |
| `inflight` | 2 × séquences, `queue_max` du service au plus | Demandes envoyées à la fois à un service. Le reste attend dans l'aiguilleur, pour que la vidange reste courte |

Une bascule de A vers B, dans l'ordre :

1. Une demande pour B attend, A a passé sa durée minimale, et A est libre ou la patience est dépassée.
2. **B est en `standby`** : sinon A continue de servir. Rien n'est rendu avant de savoir que B est prêt.
3. Les nouvelles demandes pour A restent en file. Celles qui sont en cours finissent, sans limite de durée : **aucune génération n'est coupée**. Dès que plus personne n'attend B, ou que B n'est plus prêt, A reprend sans attendre cette fin. Les demandes en cours sont celles que A déclare (`running`), pas seulement celles de cet aiguilleur.
4. `release` à A. L'aiguilleur attend que A ne soit plus ni `active`, ni `leaving`.
5. `load` à B. Les demandes de B partent dès `active`.
6. **Si B échoue** : ses demandes reçoivent l'erreur, B est écarté pour un temps, et `load` part vers A dès qu'il est en `standby`. Les demandes de A n'ont rien perdu.

Si personne ne tient les machines (démarrage, mort du moteur actif), l'aiguilleur charge le modèle de la plus vieille demande qui en nomme un, sinon le dernier qui a servi, sinon le premier de la liste.

Une demande n'est envoyée qu'**une fois** à un service. Si le service meurt avant de répondre, le client reçoit 502 et décide lui-même.
Si l'aiguilleur meurt, les demandes qui attendaient en lui sont perdues, et leurs clients voient la connexion se fermer.
Un client qui ne lit plus sa réponse, ou n'envoie plus rien, pendant 120 s est coupé : sa génération retiendrait les machines sans fin. Un client parti est vu en une demi-seconde, même sans flux : l'aiguilleur ferme alors sa connexion au service.
La clé et la taille (64 Mio au plus) sont contrôlées avant de lire le corps. `SIGTERM` finit l'aiguilleur aussitôt.
Une demande sans champ `model` va au modèle qui sert, ou à celui qui arrive pendant une bascule. Elle n'en cause pas. Un nom inconnu reçoit 404, sauf si un modèle porte l'alias `*`.

## Lanceur

`deploy/compose.yml` lance un service, avec un fichier de variables et un projet par modèle, sur chaque machine. `deploy/compose.switch.yml` lance l'aiguilleur sur la tête, avec `switch.json`.
`deploy/exacta.env.example` dit ce qui doit différer entre les modèles : `QE_NAME`, `QE_IMAGE`, `QE_PORT`, `QE_SERVED_NAME`, `QE_CTRL_PORT`, `NCCL_RAS_ADDR`.
Le paquet `package/` ne relance pas le rang 1 : il refuse `QE_STANDBY=1`.

## Deux moteurs connectés sur le même lien

À donner différents pour chaque service : `QE_CTRL_PORT`, `QE_PORT`, `NCCL_RAS_ADDR` (port 28028 par défaut, un par travail selon la documentation de NCCL).
À partager sans conflit : la carte (chaque processus a ses paires de files), l'identifiant GID, l'interface. Les ports d'amorçage de NCCL et du transfert des poids sont pris libres.

## Limites connues

- `QE_MAX_QUEUE` d'un service doit rester au-dessus de deux fois ses séquences (64 par défaut). En dessous, une place libérée par un client parti, ou un aiguilleur relancé, peut donner un 503 à la demande suivante.
- Certaines options incompatibles entre elles ne sont refusées qu'après l'allocation. C'est alors un échec de chargement, donc un retour à A, et non un refus avant `STANDBY`.
- Un processus figé dans le pilote ne finit pas, même tué. Son jeton reste pris : aucun autre moteur ne charge, et l'erreur le dit. Il faut alors redémarrer la machine.
- Tous les clients passent par l'aiguilleur. Un client branché directement sur un service, qui garde sa connexion mais ne lit plus son flux, retient ce service sans fin : seul l'aiguilleur coupe après 120 s.
- Après la mort de A pendant qu'il sert, ses générations en cours sont perdues, comme aujourd'hui.
- Chaque bascule crée un contexte CUDA neuf.

# LLM Sonar

Petit modèle Transformer causal de **1 852 992 paramètres**, compatible avec Python. Le modèle utilise une tokenisation octet par octet UTF-8 et une interface web locale construite avec la bibliothèque standard Python.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sur Linux CPU, vous pouvez installer PyTorch avec :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Lancer l'interface

```bash
python main.py
```

Ouvrez ensuite [http://127.0.0.1:8000](http://127.0.0.1:8000). Le serveur écoute uniquement sur `127.0.0.1` : il n'est pas accessible depuis un autre ordinateur.

Pour générer directement dans le terminal :

```bash
python main.py --prompt "Bonjour ! Présente-toi."
```

Cliquer sur `main.py` sur GitHub affiche seulement son code source. L'interface doit être lancée localement avec la commande ci-dessus.

## Réentraîner

Le dépôt contient un checkpoint de démonstration et un petit corpus français. Pour réentraîner :

```bash
python train.py --steps 300
```

Le checkpoint est écrit dans `checkpoints/sonar.pt`. Les sorties de ce modèle de démonstration sont limitées et doivent être vérifiées ; il ne s'agit pas d'un modèle de production.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Structure

- `sonar/model.py` : architecture du Transformer et chargement du checkpoint.
- `sonar/generation.py` : encodage UTF-8 et génération de texte.
- `main.py` : serveur HTTP local et interface.
- `train.py` : entraînement sur le corpus.
- `templates/index.html` : page de l'interface.

# Public-Release Kaggle Kernels

Clean copies of all 8 Kaggle Cloud runners used in this study, with the temporary private dataset
`avioon/tabpfn4-private-token` completely removed and replaced with Kaggle Secrets:

```python
from kaggle_secrets import UserSecretsClient
os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
```

## Before Making Public
1. Add your own `TABPFN_TOKEN` under **Add-ons → Secrets** in each Kaggle notebook.
2. Delete the temporary private dataset `avioon/tabpfn4-private-token` from Kaggle.
3. Flip `"is_private": false` only when you are ready to publish.

from typing import Literal, get_args

Intent = Literal["product_search", "product_detail", "purchase_faq", "out_of_scope"]
INTENT_LABELS = get_args(Intent)

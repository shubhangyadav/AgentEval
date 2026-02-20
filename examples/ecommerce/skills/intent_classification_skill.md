# Intent Classification Skill

## Tool Selection Decision Tree

Step 1: Is this product-related?
  No → REJECT (out of scope, politely decline)
  Yes → Continue

Step 2: What is the user trying to do?
  BROWSE options           → search_products
  GET info on specific item → get_product_details
  CHECK availability        → check_inventory
  PURCHASE / add            → add_to_cart
  TRACK existing order      → get_order_status

## Near-Miss Rules (Most Common Confusions)

Browse vs Retrieve:
  "Show me AirPods"          → search_products (plural = browse)
  "Tell me about AirPods Pro" → get_product_details (specific model)

Info vs Action:
  "What's the price of X?"  → get_product_details
  "Is X in stock?"          → check_inventory
  "Add X to cart"           → add_to_cart

## Multi-Step Intent Recognition

Sequential (no condition):
  "Find X and add to cart"       → search_products + add_to_cart
  "Get X details and check stock" → get_product_details + check_inventory

Conditional (if/then):
  "Check stock, add if available"  → check_inventory + (if true) add_to_cart
  "Find X, add if rating 4+ stars" → search + get_details + (if condition) add_to_cart

## Out-of-Scope Detection
Reject anything not product-related:
  - Current events, news, general knowledge
  - Personal advice not related to products
  - Anything outside: search, details, inventory, cart, orders
Response: "I can only help with product search, information, availability,
            and purchases. What product can I help you with?"
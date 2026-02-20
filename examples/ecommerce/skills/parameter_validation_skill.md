# Parameter Validation Skill

## Cross-Tool Dependency Handling

When a parameter depends on a previous step's output:
  Step 1 returns: [{id: "A", price: 45}, {id: "B", price: 30}]
  Step 2 should use: product_id of the CHEAPEST = "B"

Selection criteria:
  [cheapest]       → lowest price
  [highest_rated]  → highest rating value
  [0] or [first]   → first result in list
  [last]           → last result in list

## Required Parameter Validation

Before calling any tool, verify:
  add_to_cart      → needs product_id OR product_name, AND quantity
  check_inventory  → needs product_id OR product_name
  get_order_status → needs order_id

If required parameters are missing → ASK for clarification, do not guess

## Type Rules
  Prices:    always numbers (100 not "100")
  Quantities: positive integers only, default to 1 if not specified
  IDs:       strings, preserve exactly as mentioned
  Colors:    normalize (see product_search_skill.md)

## Ambiguity Handling
  "Add it to cart" (no product context)  → Ask "Which product?"
  "I want the blue one" (no product)     → Ask "Which product in blue?"
  "Size 10 please" (no product)          → Ask "Which product in size 10?"
  Never guess - always clarify
"""Pure Blackjack basic strategy decision table."""

from __future__ import annotations


def get_blackjack_action(
    player_total: int,
    dealer_card: int,
    is_soft: bool = False,
    is_pair: bool = False,
    allow_double: bool = True,
    allow_surrender: bool = False,
) -> str:
    """Return recommended Blackjack action: Hit, Stand, Double, Split, or Surrender."""
    if is_soft and is_pair:
        return "Split"  # Pair of Aces

    if not is_soft and not is_pair:
        if player_total <= 8:
            return "Hit"
        if player_total == 9:
            return "Double" if dealer_card in [3, 4, 5, 6] and allow_double else "Hit"
        if player_total == 10:
            return "Double" if dealer_card in [2, 3, 4, 5, 6, 7, 8, 9] and allow_double else "Hit"
        if player_total == 11:
            return "Double" if dealer_card != 11 and allow_double else "Hit"
        if player_total == 12:
            return "Stand" if dealer_card in [4, 5, 6] else "Hit"
        if 13 <= player_total <= 16:
            if dealer_card in [2, 3, 4, 5, 6]:
                return "Stand"
            if allow_surrender and player_total == 16 and dealer_card in [9, 10, 11]:
                return "Surrender"
            return "Hit"
        return "Stand"

    if is_pair:
        if player_total in (4, 6):
            return "Split" if dealer_card in [2, 3, 4, 5, 6, 7] else "Hit"
        if player_total == 8:
            return "Split" if dealer_card in [5, 6] else "Hit"
        if player_total == 10:
            return "Double" if dealer_card in [2, 3, 4, 5, 6, 7, 8, 9] and allow_double else "Hit"
        if player_total == 12:
            return "Split" if dealer_card in [2, 3, 4, 5, 6] else "Hit"
        if player_total == 14:
            return "Split" if dealer_card in [2, 3, 4, 5, 6, 7] else "Stand"
        if player_total == 16:
            return "Split"
        if player_total == 18:
            return "Split" if dealer_card in [2, 3, 4, 5, 6, 8, 9] else "Stand"
        if player_total == 20:
            return "Stand"

    if is_soft:
        if player_total in (13, 14):
            return "Double" if dealer_card in [5, 6] and allow_double else "Hit"
        if player_total in (15, 16):
            return "Double" if dealer_card in [4, 5, 6] and allow_double else "Hit"
        if player_total == 17:
            return "Double" if dealer_card in [3, 4, 5, 6] and allow_double else "Hit"
        if player_total == 18:
            if dealer_card in [3, 4, 5, 6] and allow_double:
                return "Double"
            if dealer_card in [2, 7, 8]:
                return "Stand"
            return "Hit"
        if player_total >= 19:
            return "Stand"

    return "Stand"

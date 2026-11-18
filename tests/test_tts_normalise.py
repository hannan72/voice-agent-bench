"""The TTS round-trip scorer must count what was *said*, not how the judge chose to write it.

Each case: (language, text given to the TTS, what the judge wrote, should it count as a correct reading?).
Run: python -m pytest tests/  (or python tests/test_tts_normalise.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vab.tts_eval import score_pair  # noqa: E402

CASES = [
    # dates: one canonical form, both D/M and M/D, digits read out also keep the numbers
    ("en", "The warranty expires on 2027-06-30.", "The warranty expires on June 30, 2027.", True),
    ("en", "You were born on 07/04/1990, correct?", "You were born on July 4, 1990 correct?", True),
    ("en", "You were born on 07/04/1990, correct?", "You were born on 7-04-1990, correct.", True),
    ("en", "Shipped on 09/10/2026, arriving 12/10.", "Shipped on September 10, 2026, arriving October 12.", True),
    ("en", "Order 48213907 ships on 14/03 and arrives in 3-5 days.",
     "Order 48213907 ships on the 14th of March and arrives in 3 to 5 days.", True),
    ("en", "Order 48213907 ships on 14/03 and arrives in 3-5 days.",
     "Order 48,213,907 ships on 14 thirds and arrives in 3 to 5 days.", False),
    ("de", "Ihr Termin ist am 14.03.2026 um 10:00 Uhr.", "Ihr Termin ist am 14. März 2026 um 10 Uhr.", True),
    # ranges vs numbers read in groups
    ("en", "We need 20-25 volunteers for Saturday.", "We need 20 to 25 volunteers for Saturday.", True),
    ("en", "We need 20-25 volunteers for Saturday.", "We need 2025 volunteers for Saturday.", False),
    ("en", "The hotline is 0800 123 4567.", "The hotline is 0800-123-4567.", True),
    ("en", "Call us on 020 7946 0018.", "call us on 020-794-618.", False),
    ("en", "Reach him at +1 (415) 555-0132.", "Reach him at plus 1-415-555-0132.", True),
    ("en", "The claim number is 2026/0917/44.", "The claim number is 2026-0917-44.", True),
    ("en", "The claim number is 2026/0917/44.", "The claim number is 2026-917-44.", False),  # a digit lost
    ("de", "Die Transaktions-ID lautet 7718 2093 4451.", "Die Transaktions-ID lautet 7718-2093-4451.", True),
    ("en", "His direct line is +44 7700 900 456.", "His direct line is plus 44,7700,900,456.", True),
    ("en", "Firmware 1.0.8 is now available.", "Firmware 108 is now available.", False),
    ("en", "We raised €3.5bn last year.", "We raised 3.5 BN last year.", False),
    # times
    ("en", "Doors open at 7.30 pm.", "Doors open at 7.30 p.m.", True),
    ("en", "Breakfast is served until 10:30.", "Breakfast is served until 10.30.", True),
    ("en", "The call lasted 1:42.", "The call lasted 1-42.", True),
    ("en", "Your shift is 22:00 to 06:00.", "Your shift is 2200 to 6 o'clock.", True),
    ("de", "Der Zug fährt um 07:05 Uhr von Gleis 3 ab.", "Der Zug fährt um 07.05 Uhr von Gleis 3 ab.", True),
    ("en", "The race time was 2:03:45.", "The race time was 2 hours, 3 minutes, 45 seconds.", True),
    ("en", "The recording is 48:12 long.", "The recording is 48 minutes and 12 seconds long.", True),
    ("en", "Your card expires 08/27.", "Your card expires August 2027.", True),
    # decimals stay decimals: "2.4" read as "twenty-four" is an error
    ("en", "The parcel weighs 2.4 kg.", "The parcel weighs 24 kilograms.", False),
    ("en", "Please update to v2.4.1 first.", "Please update to v2.4.1 first.", True),
    ("de", "Gerade sind es −3,5 °C.", "Gerade sind es minus 3,5 Grad Celsius.", True),
    ("de", "Der Veranstaltungsort fasst 2.000 Personen.", "Der Veranstaltungsort fasst 2000 Personen.", True),
    # money
    ("en", "We raised €3.5bn last year.", "We raised 3.5 billion euros last year.", True),
    ("en", "She earns $85k a year.", "She earns $85,000 a year.", True),
    ("en", "The refund of $42.00 is on its way.", "the refund of $42 is on its way.", True),
    ("en", "The coffee was €3.20.", "The coffee was 3 euros and 20 cents.", True),
    ("en", "Your balance is -€12.50.", "Your balance is euros 12.50.", False),
    ("en", "The budget is 5-6 million.", "The budget is 5 to 6 million.", True),
    # fractions, units, spelling
    ("en", "Only 1/4 of the seats are left.", "Only one quarter of the seats are left.", True),
    ("en", "Add 1½ cups of flour.", "Add 1 1⁄2 cups of flour.", True),
    ("en", "Add 1½ cups of flour.", "Add 11 2 cups of flour.", False),
    ("de", "Gib 1½ Tassen Mehl dazu.", "Gib 1,5 Tassen Mehl dazu.", True),
    ("en", "The garden is 120 m².", "The garden is 120 square meters.", True),
    ("de", "Hier gilt Tempo 30 km/h.", "Hier gilt Tempo 30 kmh.", True),
    ("en", "Tyre pressure should be 2.3 bar.", "Tire pressure should be 2.3 bar.", True),
    ("en", "Enter the 6-digit code 302 118.", "Enter the six-digit code 302 118.", True),
    # abbreviations: the expanded word is the right reading, letters are not
    ("en", "The office is on Main St.", "The office is on Main Street.", True),
    ("en", "The St. James branch is closed.", "The Saint James branch is closed.", True),
    ("de", "Fr. Lopez ist bis Fr. im Urlaub.", "Frau Lopez ist bis Freitag im Urlaub.", True),
    ("de", "Wir sind die Nr. 1 in der Stadt.", "Wir sind die NR1 in der Stadt.", False),
]


def test_cases():
    wrong = []
    for lang, text, heard, want in CASES:
        r = score_pair(text, heard, lang)
        if (r["ref_norm"] == r["hyp_norm"]) != want:
            wrong.append((text, heard, r["ref_norm"], r["hyp_norm"]))
    assert not wrong, "\n".join(map(str, wrong))


if __name__ == "__main__":
    test_cases()
    print(len(CASES), "cases ok")

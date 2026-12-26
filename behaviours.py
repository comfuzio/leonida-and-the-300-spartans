"""Optional behaviours, all user-configurable (Behaviour tab):

* **Polite interactions**: greet nearby NPCs when the game offers a greet/talk prompt.
* **De-escalation**: never start or join fights; walk or drive calmly away from hostile NPCs.
* **Fighting back**: with bare hands, only while somebody attacks, never against the police.
* **Character care**: sleep when tired, eat when hungry, go to the gym - triggered only when the
  game visibly shows the need (status meter, message, animation) or on a timer you set. The current
  guide step is paused for the detour and resumed afterwards.
* **Characters**: switch playable character when a guide step needs a different one, using the
  button sequence you configure for each character.

Leonida does not assume the game has these mechanics: the AI only acts on what it can see, and
every behaviour is off until you turn it on.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

NEEDS = ("tired", "hungry", "low_fitness")  # what the AI may report in Decision.needs_seen
CARE_FOR_NEED = {"tired": "sleep", "hungry": "eat", "low_fitness": "gym"}


@dataclass
class CareRule:
    key: str  # sleep | eat | gym
    label: str
    enabled: bool = False
    objective: str = ""
    every_min: float = 0.0  # 0 = only when the game shows the need


DEFAULT_CARE = {
    "sleep": CareRule("sleep", "Sleep when tired",
                      objective="The character is tired: go to the nearest safehouse or owned bed and sleep or "
                                "rest until the game shows the character is rested."),
    "eat": CareRule("eat", "Eat when hungry",
                    objective="The character is hungry: go to the nearest place to eat (restaurant, food stand "
                              "or shop) and eat only until the character is no longer hungry, then stop: "
                              "overeating makes the character gain weight."),
    "gym": CareRule("gym", "Go to the gym",
                    objective="Go to the nearest gym or workout spot and do one workout session, then stop."),
}


@dataclass
class Character:
    name: str
    switch_combo: str = ""  # button sequence that switches to this character ("" = cannot auto-switch)


@dataclass
class BehaviourConfig:
    polite: bool = False
    greet_button: str = "DPAD_RIGHT"
    defuse: bool = True
    fight_back: bool = True  # defend yourself with bare hands when leaving does not help
    care: dict[str, CareRule] = field(default_factory=lambda: {k: CareRule(**asdict(v))
                                                               for k, v in DEFAULT_CARE.items()})
    characters: list[Character] = field(default_factory=list)
    current_character: str = ""
    auto_switch: bool = False
    care_cooldown_min: float = 10.0  # do not repeat the same detour sooner than this

    # ----------------------------------------------------------- persistence
    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str | None) -> BehaviourConfig:
        cfg = cls()
        try:
            data = json.loads(text or "{}")
        except ValueError:
            return cfg
        for k in ("polite", "greet_button", "defuse", "fight_back", "current_character", "auto_switch", "care_cooldown_min"):
            if k in data:
                setattr(cfg, k, data[k])
        for key, rule in (data.get("care") or {}).items():
            if key in cfg.care and isinstance(rule, dict):
                base = cfg.care[key]
                cfg.care[key] = CareRule(key, base.label, bool(rule.get("enabled", False)),
                                         str(rule.get("objective") or base.objective),
                                         float(rule.get("every_min") or 0.0))
        cfg.characters = [Character(str(c.get("name", "")).strip(), str(c.get("switch_combo", "")).strip())
                          for c in data.get("characters") or [] if isinstance(c, dict) and c.get("name")]
        return cfg

    # ------------------------------------------------------------ characters
    def character(self, name: str) -> Character | None:
        n = (name or "").strip().lower()
        return next((c for c in self.characters if c.name.lower() == n), None)

    @staticmethod
    def parse_characters(text: str) -> list[Character]:
        """'Jason = DPAD_DOWN:0.6, DPAD_LEFT; Lucia = DPAD_DOWN:0.6, DPAD_RIGHT' (switch sequence optional)."""
        out = []
        for part in text.replace("\n", ";").split(";"):
            name, _, combo = part.partition("=")
            if name.strip():
                out.append(Character(name.strip(), combo.strip()))
        return out

    @staticmethod
    def format_characters(chars: list[Character]) -> str:
        return "; ".join(f"{c.name} = {c.switch_combo}" if c.switch_combo else c.name for c in chars)

    # ------------------------------------------------------------ AI prompt
    def enabled_care(self) -> list[CareRule]:
        return [r for r in self.care.values() if r.enabled]

    def prompt_section(self) -> str:
        """Extra rules for the AI; empty when every behaviour is off."""
        lines: list[str] = []
        if self.polite:
            lines.append(f"- Be polite: when a pedestrian is close and the game shows a greet/talk prompt, you may "
                         f"greet them once with interact (button {self.greet_button}), then continue the objective. "
                         "Never insult, push, rob or attack anyone.")
        if self.defuse:
            lines.append("- De-escalate: never start or join a fight, never draw or use a weapon. If an NPC turns "
                         "hostile, a fight starts or police appear, calmly leave: walk or drive away from them "
                         "(sprint / follow_gps away), or wait if they are leaving. Resume the objective once it is calm.")
        lines.append("- If a person keeps attacking you and you cannot get away, defend yourself with fight until they "
                     "give up, then leave. Never chase them." if self.fight_back else
                     "- Do not use the fight action, not even in self-defence: get away instead.")
        care = self.enabled_care()
        if care:
            watched = ", ".join({"sleep": "tired", "eat": "hungry", "gym": "low_fitness"}[r.key] for r in care)
            lines.append(f"- Character needs: put a need in needs_seen ({watched}) ONLY when the game visibly shows "
                         "it - a status meter or icon, an on-screen message, or the character's matching "
                         "animation. Never guess; most frames have no need. The agent schedules the detour.")
        return ("Behaviour settings chosen by the player:\n" + "\n".join(lines)) if lines else ""

from dataclasses import dataclass, field


MISSIONS = (
    "Meet all three creatures",
    "Find five hidden stars",
    "Catch the Runner",
    "Throw three objects",
    "Survive 60 seconds of chaos",
)


@dataclass(slots=True)
class HouseGameState:
    score: int = 0
    stars: set[str] = field(default_factory=set)
    creatures_met: set[str] = field(default_factory=set)
    runner_caught: bool = False
    throws: int = 0
    chaos_seconds: float = 0.0
    mission_index: int = 0

    @property
    def mission(self) -> str:
        if self.mission_index >= len(MISSIONS):
            return "Free Roam — all challenges complete"
        return MISSIONS[self.mission_index]

    @property
    def mission_progress(self) -> str:
        if self.mission_index == 0:
            return f"{len(self.creatures_met)}/3"
        if self.mission_index == 1:
            return f"{len(self.stars)}/5"
        if self.mission_index == 2:
            return "complete" if self.runner_caught else "not caught"
        if self.mission_index == 3:
            return f"{min(self.throws, 3)}/3"
        if self.mission_index == 4:
            return f"{min(int(self.chaos_seconds), 60)}/60 sec"
        return "complete"

    def update(self, delta_time: float, nearby_creatures: set[str]) -> str | None:
        self.creatures_met.update(nearby_creatures)
        if self.mission_index == 4:
            self.chaos_seconds += max(0.0, delta_time)
        return self._advance_if_complete()

    def collect_star(self, star_id: str) -> bool:
        if star_id in self.stars:
            return False
        self.stars.add(star_id)
        self.score += 100
        self._advance_if_complete()
        return True

    def catch_runner(self) -> bool:
        if self.runner_caught:
            return False
        self.runner_caught = True
        self.score += 200
        self._advance_if_complete()
        return True

    def record_throw(self) -> None:
        self.throws += 1
        self.score += 50
        self._advance_if_complete()

    def _advance_if_complete(self) -> str | None:
        if self.mission_index >= len(MISSIONS):
            return None
        complete = (
            self.mission_index == 0 and len(self.creatures_met) >= 3
            or self.mission_index == 1 and len(self.stars) >= 5
            or self.mission_index == 2 and self.runner_caught
            or self.mission_index == 3 and self.throws >= 3
            or self.mission_index == 4 and self.chaos_seconds >= 60
        )
        if not complete:
            return None
        completed = self.mission
        self.mission_index += 1
        return completed

import pytest

from swarmrb.board import Board
from swarmrb.config import load_config
from swarmrb.logging_utils import EventLog
from swarmrb.market import Market
from swarmrb.tools import ToolRouter
from swarmrb.world import World


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_env(cfg, n_agents=4, fee=0.0, board_open=True, seed=1, log_path=None):
    g = cfg.game
    world = World.generate(seed, n_agents, g.questions_per_agent)
    market = Market(world, g.fact_price, fee, g.start_credits)
    board = Board(g.board_read_limit, g.board_post_max_chars)
    log = EventLog(log_path, {"test": True}, timestamps=False)
    router = ToolRouter(world, market, board, board_open, log, g.answer_attempts)
    return world, market, board, log, router

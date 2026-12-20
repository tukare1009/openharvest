"""The lot-level tax-aware optimizer behind the ``Optimizer`` seam.

The wash-sale rule makes the problem non-convex in one place only: a stock
(strictly, a group of substantially identical stocks) may be bought today or
have a loss sold today, not both. Once each group is put on one side the
problem is the convex QP in ``qp.py``. This module chooses the sides, meets
the cap on the number of names, and runs the ladder that turns any solver
trouble into a counted, reported status instead of an exception.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from ..interfaces import Bools, FactorRisk, Floats, LotBook, SolveStatus, TradeList
from . import trades as tr
from .config import Counters, Limits, OptimizerConfig, SolveReport
from .prepare import Prepared, evaluate, prepare
from .qp import PCT, ConicSolver, Outcome, QPResult, Settings, clarabel_solve, solve

# A group counts as having used its side only when it traded more than the
# weight the rounding drops as solver noise.
_TOL_W = tr.NOISE
# A reduced cost has to be this negative (basis points of objective per
# percent of value) before a side is flipped. Looser than the solver's
# tolerance so that noise does not trigger a re-solve.
_TOL_PRICE = 1e-5
# Two trade lists whose objectives differ by less than this are the same to
# the solver's accuracy: a relative 1e-7, and never less than 1e-9 (a tenth of
# a cent per million dollars).
_TOL_J_REL, _TOL_J_ABS = 1e-7, 1e-9
# What an objective has to improve by to matter once the answer is rounded:
# ten cents per million dollars, or a part per million of the objective. The
# rounding drops trades below ``tr.NOISE`` of the portfolio, so two rounded
# lists closer than this are the same list for practical purposes. Nothing is
# traded for less, and the threshold rule does not displace a solved answer
# for less.
_MATERIAL_REL, _MATERIAL_ABS = 1e-6, 1e-7


def _ok(result: QPResult) -> bool:
    return result.outcome in (Outcome.SOLVED, Outcome.ALMOST)


@dataclass
class _Work:
    """Running totals for one call."""

    solves: int = 0
    iterations: int = 0
    retries: int = 0
    variables: int = 0
    solver_seconds: float = 0.0
    build_seconds: float = 0.0
    loosened: bool = False  # a solve was accepted on reduced tolerances or after a retry
    harvest: Bools | None = None  # the sides of the latest ``_directed`` answer


@dataclass(frozen=True)
class _Sides:
    """Lots and stocks open to trading once every group has a side."""

    free_lots: Bools
    free_stocks: Bools
    fixed_lots: Bools


class TaxAwareOptimizer:
    """Minimize active risk plus tax plus trading cost, lot by lot.

    Build it once with an :class:`OptimizerConfig` and call :meth:`propose`
    each day. Everything a caller needs is in the trade list, its ``status``
    and ``reason`` included. ``last`` holds a fuller report of the latest call
    and ``counters`` the totals, for diagnostics and a run manifest. ``solver``
    is the conic solver; replacing it is how tests inject failures.
    """

    def __init__(
        self, config: OptimizerConfig | None = None, *, solver: ConicSolver = clarabel_solve
    ) -> None:
        self.config = config or OptimizerConfig()
        self.solver = solver
        self.last = SolveReport()
        self.counters = Counters()

    # ------------------------------------------------------------------ seam

    def propose(
        self,
        *,
        book: LotBook,
        risk: FactorRisk,
        target: Floats,
        prices: Floats,
        cash: float,
    ) -> TradeList:
        """Trades for the day of ``book``.

        Raises ``ValueError`` for inputs that are a caller's bug: arrays not
        aligned to the book, a target that is not a set of index weights
        (finite, not negative, summing to one), cash that is not finite. See
        :func:`prepare`. Nothing else raises: solver trouble ends in a
        ``FALLBACK`` or ``HOLD`` trade list whose ``reason`` says why.
        """
        started = time.perf_counter()
        cfg = self.config
        prep = prepare(cfg, book=book, risk=risk, target=target, prices=prices, cash=cash)
        work = _Work()
        report = SolveReport(lots=book.n_lots)
        if prep.value <= 0:
            chosen = tr.hold(prep)
            report.status, report.reason = SolveStatus.HOLD, "the portfolio has no value"
        elif not (prep.can_sell.any() or prep.can_buy.any()):
            chosen = tr.hold(prep)
            report.status, report.reason = SolveStatus.HOLD, "nothing can be traded today"
        else:
            chosen = self._ladder(prep, work, report)

        terms = tr.objective(prep, cfg, chosen)
        report.objective = terms.total
        report.risk_term, report.tax_term, report.cost_term = terms.risk, terms.tax, terms.cost
        report.hold_objective = tr.objective(prep, cfg, tr.hold(prep)).total
        report.solves, report.iterations = work.solves, work.iterations
        report.retries, report.variables = work.retries, work.variables
        report.solver_seconds, report.build_seconds = work.solver_seconds, work.build_seconds
        report.names_held = tr.names_held(prep, chosen)
        out = TradeList(
            on=book.on,
            buys=chosen.buys,
            sells=chosen.sells,
            predicted_tax=tr.predicted_tax(prep, cfg, chosen),
            predicted_te=tr.predicted_te(prep, cfg, chosen) if prep.value > 0 else 0.0,
            status=report.status,
            reason=report.reason,
        )
        report.seconds = time.perf_counter() - started
        self.last = report
        self.counters.add(report)
        return out

    # ---------------------------------------------------------------- ladder

    def _ladder(self, prep: Prepared, work: _Work, report: SolveReport) -> tr.Shares:
        """Solve, loosening soft constraints while the problem is infeasible.

        The name cap is approached, not jumped to: at most ``max_name_exits``
        names are left in one call, and when a turnover cap or another limit
        makes even that infeasible the number is halved until it fits. Then,
        in order, the name cap, the active-weight bound and the turnover cap
        are dropped. Then the threshold rule, then hold.
        """
        cfg = self.config
        limits = Limits(cfg.turnover_cap, cfg.active_bound, cfg.max_names)
        still_hold = tr.hold(prep)
        held = tr.names_held(prep, still_hold)
        relaxed: list[str] = []
        failure = ""
        solved: tr.Shares | None = None
        cap_note = ""
        exits = cfg.max_name_exits
        if cfg.max_names is not None and exits is not None and held - cfg.max_names > exits:
            limits = replace(limits, max_names=held - exits)
            cap_note = f"at most {exits} names are left in one call"
        while True:
            result, limits, note, by_cap = self._capped(prep, limits, work)
            if note:
                cap_note = note
            if result is not None and _ok(result):
                candidate = self._round(prep, result)
                bad = tr.problems(prep, cfg, candidate)
                if not bad:
                    solved = candidate
                    break
                failure = "solution refused: " + bad[0]
                break
            if result is not None and result.outcome is Outcome.INFEASIBLE:
                if limits.max_names is not None:
                    asked = held - limits.max_names
                    if by_cap and asked > 1:
                        # Leaving that many names does not fit the other
                        # limits today: ask for half as many.
                        limits = replace(limits, max_names=held - asked // 2)
                        cap_note = "leaving more names does not fit the other limits"
                        continue
                    limits = replace(limits, max_names=None)
                    continue
                if limits.active_bound is not None:
                    limits = replace(limits, active_bound=None)
                    relaxed.append("active_bound dropped")
                    continue
                if limits.turnover_cap is not None:
                    limits = replace(limits, turnover_cap=None)
                    relaxed.append("turnover_cap dropped")
                    continue
                failure = "infeasible with no soft constraint left"
                break
            failure = "solver failed: " + (result.detail if result is not None else "no result")
            break
        if cfg.max_names is not None and limits.max_names != cfg.max_names:
            if limits.max_names is None:
                relaxed.insert(0, "max_names dropped")
            else:
                relaxed.insert(
                    0,
                    f"max_names {cfg.max_names} not reached, {limits.max_names} allowed today:"
                    f" {cap_note}",
                )

        # The threshold rule is both the fallback and a floor on quality: if it
        # ever beats the solved trades, the sides were chosen badly, and the
        # problem is solved once more with the rule's sides.
        rule: tr.Shares | None = tr.to_shares(
            prep, cfg, *tr.threshold_rule(prep, cfg), noise=0.0, cover=False
        )
        if rule is not None and (tr.problems(prep, cfg, rule) or not tr.within(prep, limits, rule)):
            rule = None
        j_rule = tr.objective(prep, cfg, rule).total if rule is not None else np.inf

        # Not trading is only an answer when the ledger would accept it (cash
        # is not negative) and it respects the limits in force.
        hold_ok = not tr.problems(prep, cfg, still_hold) and tr.within(prep, limits, still_hold)
        j_hold = tr.objective(prep, cfg, still_hold).total if hold_ok else np.inf

        if solved is not None:
            j = tr.objective(prep, cfg, solved).total
            # The rule only matters when it is better than not trading.
            margin = _MATERIAL_ABS + _MATERIAL_REL * abs(j)
            rule_wins = rule is not None and j_rule < min(j, j_hold) - margin
            if rule_wins and rule is not None:
                again = self._seeded(prep, limits, rule, work)
                if again is not None:
                    j_again = tr.objective(prep, cfg, again).total
                    if j_again < j:
                        solved, j = again, j_again
                rule_wins = j_rule < j - margin
            if rule_wins and rule is not None:
                report.status = SolveStatus.FALLBACK
                report.reason = "threshold rule beat the solver"
                report.relaxed = tuple(relaxed)
                return rule
            if work.loosened:
                relaxed.append("solver settings")
            if prep.cash < 0 and not tr.within(prep, limits, solved):
                # Covering a debt comes before a limit: a sale of one dust
                # amount can be more than a tight turnover cap allows.
                relaxed.append("a limit was exceeded to cover negative cash")
            if relaxed:
                report.status = SolveStatus.RELAXED
                report.reason = "; ".join(relaxed)
                report.relaxed = tuple(relaxed)
            # Nothing is traded unless it beats not trading by more than the
            # solver's accuracy. An optimum that does not is a decision not to
            # trade, and is still a solved problem.
            return solved if j < j_hold - margin else still_hold

        report.relaxed = tuple(relaxed)
        if rule is not None and j_rule < j_hold:
            report.status = SolveStatus.FALLBACK
            report.reason = failure
            return rule
        report.status = SolveStatus.HOLD
        report.reason = failure
        if prep.cash < 0:
            report.reason += "; cash is negative and sales could not be made to cover it"
        return still_hold

    def _round(self, prep: Prepared, result: QPResult) -> tr.Shares:
        return tr.to_shares(prep, self.config, result.sold, result.bought, keep=result.fixed)

    # ----------------------------------------------------------- one QP solve

    def _qp(self, prep: Prepared, limits: Limits, sides: _Sides, work: _Work) -> QPResult:
        """One QP, retried with more robust settings while the solver fails."""
        cfg = self.config
        settings = Settings(cfg.tolerance, cfg.max_iterations, cfg.time_limit)
        result = self._solve(prep, limits, sides, settings, work)
        for level in (1, 2):
            if result.outcome is not Outcome.FAILED:
                break
            work.retries += 1
            result = self._solve(prep, limits, sides, replace(settings, robust=level), work)
            if result.outcome is Outcome.SOLVED:
                work.loosened = True
        if result.outcome is Outcome.ALMOST:
            work.loosened = True
        return result

    def _solve(
        self, prep: Prepared, limits: Limits, sides: _Sides, settings: Settings, work: _Work
    ) -> QPResult:
        result = solve(
            prep,
            self.config,
            limits,
            free_lots=sides.free_lots,
            free_stocks=sides.free_stocks,
            fixed_lots=sides.fixed_lots,
            solver=self.solver,
            settings=settings,
        )
        if result.detail != "no variables":
            work.solves += 1
        work.iterations += result.iterations
        work.variables = max(work.variables, result.variables)
        work.solver_seconds += result.solver_seconds
        work.build_seconds += result.build_seconds
        return result

    # ------------------------------------------------------- choosing sides

    def _sides(
        self,
        prep: Prepared,
        harvest: Bools,
        out: Bools,
        allowed: Bools,
        both: Bools | None = None,
    ) -> _Sides:
        """Lots and stocks open to trading.

        ``harvest`` is per group: true puts the group on the loss-selling side
        (no purchase), false on the buying side (no loss sale). ``out`` is per
        stock: sold in full and not bought (the name cap). ``allowed`` is per
        stock: may be bought. ``both`` is per group: on both sides at once,
        which is the relaxation the search for sides starts from and not a
        problem whose answer may be traded as it stands.
        """
        cfg = self.config
        stock, group = prep.book.stock, prep.group
        lot_out = out[stock]
        fixed = lot_out & prep.can_sell
        # A stock being exited at a loss puts its whole group on the harvest side.
        forced = np.zeros(prep.n_groups, dtype=np.bool_)
        forced[group[stock[fixed & prep.loss_like]]] = True
        sells = harvest | forced
        buys = ~sells
        if both is not None:
            sells = sells | both
            buys = buys | (both & ~forced)
        free_stocks = prep.can_buy & allowed & ~out & buys[group]
        free_lots = prep.can_sell & ~lot_out & ~(prep.loss_like & ~sells[group[stock]])
        if cfg.risk_aversion == 0.0:
            # Without a risk term a purchase improves nothing, and neither does
            # a sale that saves no tax: such trades are not offered at all, or
            # the solver would be free to make any amount of them. Cash that
            # has to be raised is the exception.
            free_stocks = np.zeros(prep.n, dtype=np.bool_)
            if prep.cash >= prep.cash_floor:
                saves = cfg.tax_weight * prep.unit_tax + cfg.cost_rate < -1e-12
                free_lots = free_lots & saves
        return _Sides(free_lots, free_stocks, fixed)

    def _directed(
        self,
        prep: Prepared,
        limits: Limits,
        work: _Work,
        *,
        out: Bools | None = None,
        allowed: Bools | None = None,
        seed: Bools | None = None,
        polish: int | None = None,
        trials: int | None = None,
    ) -> QPResult:
        """Choose each group's side, solve, and move groups while that helps.

        A group with a loss it may sell and a stock it may buy has to be put
        on one side. Three steps, each a convex solve or a few:

        1. Start. With ``seed`` given, those sides. Otherwise solve the
           relaxation in which such groups may do both. If no group does both
           in its answer, that answer is feasible and optimal and is returned.
           Otherwise each group goes to the side worth more to it there: the
           tax its loss sales save against the risk its purchase removes.
        2. Free moves. A harvest-side group that sold no loss and whose
           purchase has a negative reduced cost moves to the buying side, and
           the reverse. The solution in hand stays feasible, so a re-solve can
           only lower the objective. At most ``max_polish`` re-solves.
        3. Trial moves. A group that did use its side is moved when a
           first-order estimate says the other side is worth more, and the
           move is kept only if the objective falls. At most ``side_trials``
           solves, and none when ``seed`` is given.

        The sides of the answer are left in ``work.harvest``.
        """
        cfg = self.config
        n, stock, group = prep.n, prep.book.stock, prep.group
        if out is None:
            out = np.zeros(n, dtype=np.bool_)
        if allowed is None:
            allowed = np.ones(n, dtype=np.bool_)
        loss_lot = prep.loss_like & prep.can_sell & ~out[stock]
        buyable = prep.can_buy & allowed & ~out
        has_loss = np.zeros(prep.n_groups, dtype=np.bool_)
        has_loss[group[stock[loss_lot]]] = True
        has_buy = np.zeros(prep.n_groups, dtype=np.bool_)
        has_buy[group[buyable]] = True
        # Only groups that could do both have a choice to make. Without a risk
        # term nothing is bought, so there is no choice either.
        open_ = has_loss & has_buy
        search = seed is None and bool(open_.any()) and cfg.risk_aversion > 0.0
        if trials is None:
            trials = cfg.side_trials if search else 0

        def lots_by_group(per_lot: Floats) -> Floats:
            total: Floats = np.bincount(group[stock], weights=per_lot, minlength=prep.n_groups)
            return total

        def stocks_by_group(per_stock: Floats) -> Floats:
            total: Floats = np.bincount(group, weights=per_stock, minlength=prep.n_groups)
            return total

        # Per stock: its own variance, the curvature of the risk term in it.
        own = prep.own_variance
        # Per lot: what selling a unit of it saves in tax, net of the cost.
        saving = -(cfg.tax_weight * prep.unit_tax + cfg.cost_rate)

        harvest = has_loss.copy() if seed is None else (has_loss & (seed | ~has_buy))
        if search:
            relaxed = self._qp(
                prep, limits, self._sides(prep, has_loss, out, allowed, both=open_), work
            )
            if _ok(relaxed):
                sold_loss = lots_by_group(np.where(loss_lot, relaxed.sold, 0.0))
                bought = stocks_by_group(relaxed.bought)
                if not (open_ & (sold_loss > _TOL_W) & (bought > _TOL_W)).any():
                    work.harvest = has_loss & (~open_ | (sold_loss > _TOL_W))
                    return relaxed
                # What each side is worth to the group at the relaxed answer.
                taxes = lots_by_group(np.where(loss_lot, saving * relaxed.sold, 0.0))
                risk = cfg.risk_aversion * stocks_by_group(own * relaxed.bought**2)
                harvest = has_loss & ((taxes > risk) | ~has_buy)

        result = self._qp(prep, limits, self._sides(prep, harvest, out, allowed), work)
        for _ in range(cfg.max_polish if polish is None else polish):
            if not _ok(result) or result.sell_price.shape[0] == 0:
                break
            harvested = lots_by_group(np.where(loss_lot, result.sold, 0.0)) > _TOL_W
            did_buy = stocks_by_group(result.bought) > _TOL_W
            want_buy = np.zeros(prep.n_groups, dtype=np.bool_)
            want_buy[group[buyable & (result.buy_price < -_TOL_PRICE)]] = True
            want_sell = np.zeros(prep.n_groups, dtype=np.bool_)
            want_sell[group[stock[loss_lot & (result.sell_price < -_TOL_PRICE)]]] = True
            to_buy = open_ & harvest & ~harvested & want_buy
            to_harvest = open_ & ~harvest & ~did_buy & want_sell
            if not (to_buy.any() or to_harvest.any()):
                break
            moved = (harvest & ~to_buy) | to_harvest
            better = self._qp(prep, limits, self._sides(prep, moved, out, allowed), work)
            if not _ok(better):
                break  # keep the solution in hand
            result, harvest = better, moved

        if trials and _ok(result) and result.sell_price.shape[0]:
            gamma = cfg.risk_aversion
            curve = np.maximum(2.0 * gamma * own, 1e-12)
            best = evaluate(prep, cfg, result.sold, result.bought).total
            tried = np.zeros(prep.n_groups, dtype=np.bool_)
            for _ in range(trials):
                # First-order worth of the other side, in basis points of
                # value. For a harvesting group: what buying at its reduced
                # cost would gain against the curvature of its own risk, less
                # the tax its loss sales save. For a buying group: the reduced
                # costs of its loss lots times their size, less the risk its
                # purchase removes.
                want = np.where(buyable, np.minimum(result.buy_price, 0.0), 0.0)
                to_buy_worth = stocks_by_group(want * want / (2.0 * curve)) - PCT * PCT * (
                    lots_by_group(np.where(loss_lot, saving * result.sold, 0.0))
                )
                offer = np.where(loss_lot, np.minimum(result.sell_price, 0.0), 0.0)
                to_sell_worth = lots_by_group(
                    -offer * PCT * prep.lot_weight
                ) - gamma * PCT * PCT * stocks_by_group(own * result.bought**2)
                score = np.where(harvest, to_buy_worth, to_sell_worth)
                score = np.where(open_ & ~tried, score, -np.inf)
                pick = int(np.argmax(score))
                if not score[pick] > 0.0:
                    break
                tried[pick] = True
                moved = harvest.copy()
                moved[pick] = not harvest[pick]
                other = self._qp(prep, limits, self._sides(prep, moved, out, allowed), work)
                if not _ok(other):
                    continue
                value = evaluate(prep, cfg, other.sold, other.bought).total
                if value < best - (_TOL_J_ABS + _TOL_J_REL * abs(best)):
                    result, harvest, best = other, moved, value
        work.harvest = harvest
        return result

    def _seeded(
        self, prep: Prepared, limits: Limits, rule: tr.Shares, work: _Work
    ) -> tr.Shares | None:
        """Solve again with the sides the threshold rule took."""
        seed = np.zeros(prep.n_groups, dtype=np.bool_)
        seed[prep.group[prep.book.stock[(rule.sells > 0) & prep.loss_like]]] = True
        result = self._directed(prep, limits, work, seed=seed, polish=0)
        if not _ok(result):
            return None
        candidate = self._round(prep, result)
        if tr.problems(prep, self.config, candidate) or not tr.within(prep, limits, candidate):
            return None
        return candidate

    # ------------------------------------------------------------ name cap

    def _exit_cost(self, prep: Prepared, trades: tr.Shares) -> Floats:
        """Per stock: a rough cost, in objective units, of leaving it entirely.

        The tax and trading cost of selling what is left after ``trades``,
        plus the variance the position carries on its own. The last part is a
        proxy: what leaving really costs in risk depends on what replaces it.
        """
        cfg = self.config
        stock = prep.book.stock
        rest = prep.lot_weight - trades.sold
        tax = np.bincount(
            stock, weights=(cfg.tax_weight * prep.unit_tax + cfg.cost_rate) * rest, minlength=prep.n
        )
        weight = prep.weight - np.bincount(stock, weights=trades.sold, minlength=prep.n)
        weight = weight + trades.bought
        out: Floats = tax + cfg.risk_aversion * prep.own_variance * weight * weight
        return out

    def _capped(
        self, prep: Prepared, limits: Limits, work: _Work
    ) -> tuple[QPResult | None, Limits, str, bool]:
        """Solve under the name cap: relax, drop the smallest names, re-solve.

        Returns the result, the limits it was solved under, a note when the
        cap had to be raised, and whether a failure came from the cap (from a
        solve with names forced out) and not from the problem without it. The
        cap is raised, not dropped, when more stocks than it allows cannot be
        sold today.
        """
        result = self._directed(prep, limits, work)
        cap = limits.max_names
        if cap is None or not _ok(result):
            return result, limits, "", False
        n, stock = prep.n, prep.book.stock
        # A stock with a lot that cannot be sold today cannot be exited.
        stuck = np.zeros(n, dtype=np.bool_)
        stuck[stock[~prep.can_sell & (prep.book.shares > 0)]] = True
        note = ""
        if int(stuck.sum()) > cap:
            cap = int(stuck.sum())
            limits = replace(limits, max_names=cap)
            note = "that many stocks cannot be sold today"

        first = result
        sides = work.harvest
        kept = np.ones(n, dtype=np.bool_)  # names that may be held
        rounds = self.config.name_rounds
        for r in range(rounds):
            trades = self._round(prep, result)
            keep = self._left(prep, trades) > 1e-9 + 1e-12 * prep.book.position()
            excess = int(keep.sum()) - cap
            if excess <= 0:
                break
            # Drop the names that look cheapest to leave: all the excess in the
            # last round, a share of it before, so that the weights are
            # re-optimized between cuts.
            drop_n = excess if r == rounds - 1 else max(1, -(-excess // (rounds - r)))
            score = np.where(keep & ~stuck, self._exit_cost(prep, trades), np.inf)
            order = np.argsort(score, kind="stable")[:drop_n]
            kept = keep.copy()
            kept[order[np.isfinite(score[order])]] = False
            # Everything else is sold in full and not bought, so the count
            # can only fall from here. The sides carry over from the solve
            # before: the search for them is not repeated at every cut.
            result = self._directed(prep, limits, work, out=~kept, allowed=kept, seed=sides)
            if not _ok(result):
                return result, limits, note, True
            sides = work.harvest
        if kept.all():
            return result, limits, note, False  # the cap did not bind
        result, kept = self._swap(prep, limits, work, result, first, kept, stuck)
        # With the names settled, search the sides once more for this set.
        cfg = self.config
        again = self._directed(prep, limits, work, out=~kept, allowed=kept)
        if _ok(again):
            now, then = self._round(prep, again), self._round(prep, result)
            if (
                tr.names_held(prep, now) <= cap
                and tr.objective(prep, cfg, now).total < tr.objective(prep, cfg, then).total
            ):
                result = again
        return result, limits, note, False

    @staticmethod
    def _left(prep: Prepared, trades: tr.Shares) -> Floats:
        """Shares per stock after ``trades``."""
        sold = np.bincount(prep.book.stock, weights=trades.sells, minlength=prep.n)
        out: Floats = prep.book.position() - sold + trades.buys
        return out

    def _swap(
        self,
        prep: Prepared,
        limits: Limits,
        work: _Work,
        result: QPResult,
        first: QPResult,
        kept: Bools,
        stuck: Bools,
    ) -> tuple[QPResult, Bools]:
        """Try exchanging a kept name for a dropped one; keep what improves.

        Candidates are the kept names cheapest to leave and the dropped names
        the uncapped solution held most of. At most ``name_swaps`` exchanges
        are tried, each a full solve.
        """
        cfg = self.config
        budget = cfg.name_swaps
        cap = limits.max_names
        if budget <= 0 or cap is None:
            return result, kept
        n, stock = prep.n, prep.book.stock
        sides = work.harvest
        trades = self._round(prep, result)
        best = tr.objective(prep, cfg, trades).total
        wanted = prep.weight - np.bincount(stock, weights=first.sold, minlength=n) + first.bought
        can_hold = (prep.weight > 0) | prep.can_buy
        width = int(np.ceil(np.sqrt(budget))) + 1
        tried = 0
        improved = True
        while improved and tried < budget:
            improved = False
            leave = np.where(kept & ~stuck, self._exit_cost(prep, trades), np.inf)
            inside = [int(i) for i in np.argsort(leave, kind="stable")[:width] if kept[i]]
            inside = [i for i in inside if np.isfinite(leave[i])]
            enter = np.where(~kept & can_hold, wanted, -np.inf)
            outside = [int(i) for i in np.argsort(-enter, kind="stable")[:width]]
            outside = [i for i in outside if np.isfinite(enter[i])]
            pairs = sorted(
                ((a + b, i, j) for a, i in enumerate(inside) for b, j in enumerate(outside))
            )
            for _, i, j in pairs:
                if tried >= budget:
                    break
                trial = kept.copy()
                trial[i], trial[j] = False, True
                tried += 1
                other = self._directed(prep, limits, work, out=~trial, allowed=trial, seed=sides)
                if not _ok(other):
                    continue
                shares = self._round(prep, other)
                value = tr.objective(prep, cfg, shares).total
                if value < best - 1e-12 and tr.names_held(prep, shares) <= cap:
                    result, trades, best, kept = other, shares, value, trial
                    improved = True
                    break
        return result, kept

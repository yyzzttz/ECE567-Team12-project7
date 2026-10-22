# PPO-Lag-State-Lambda — report-based reconstruction

**Provenance:** Rebuilt in October 2026 from the 10-page *ECE567 Final Report* (Team 12, Zhitao Yong et al.), pages 8–9. The original second-task source code is lost. This is **not** the recovered original implementation, and training metrics in the report have **not** been reproduced by this code.

## What the method changes

Standard PPO-Lag uses one multiplier `lambda_global`, updated from mean episodic cost (unchanged here), for all samples in each mini-batch. The Team-12 proposal uses a local coefficient `lambda_eff[i]` determined from (a) the cost critic's nonnegative estimated cost at state `s_i`, and (b) the absolute difference between a cost return/GAE bootstrap target and that estimated value. The latter is a **residual proxy**, not a rigorously calibrated uncertainty estimate.

This reconstruction uses:

```text
risk_i   = max(Vc(s_i), 0)
error_i  = abs(cost_target_i - Vc(s_i))
normalize each by mini-batch mean (+ epsilon), optionally
lambda_eff_i = clip(lambda_global * (1 + alpha*(risk_i-1) + beta*(error_i-1)), 0, lambda_max)  # if normalized
# without normalization: multiply by (1+alpha*risk_i+beta*error_i)
A_mix_i = (A_reward_i - lambda_eff_i * A_cost_i) / (1 + lambda_eff_i)
```

**Important:** The PDF describes the formula and detached risk weights, but its equations embedded as images were not available as exact machine-readable hyperparameters; this is a transparent choice consistent with the mechanism, not a verified character-for-character transcription of the lost implementation. Do not claim it reproduces original results until experiments confirm this.

## Integration with this repository's OmniSafe

Use `state_lambda.effective_lambda` and `mixed_advantage` at the point where OmniSafe's `PPOLag._compute_adv_surrogate(adv_r, adv_c)` normally constructs the advantage for PPO's `_update_actor`. The codebase's `_update_actor(obs, act, logp, adv_r, adv_c)` **does not receive cost critic targets**, so it must also obtain correctly aligned `cost_target` from the rollout buffer (`target_value_c` / GAE-bootstrapped cost return, depending on your OmniSafe version) in the same mini-batch index order. **Do not simply override `_compute_adv_surrogate` without adding these fields: otherwise risk/residual cannot be computed reliably.** Maintain the original episode-average-cost global dual update (`PPOLag._update`), PPO clipping, entropy, critics, and gradient flow. Use detached cost-critic values/targets to prevent the actor loss from backpropagating through the critic.

Run `python -m pytest tests -q` from this folder after installing PyTorch + pytest. For training, register a new algorithm class, adapt the buffer minibatch extraction and create a baseline-matched experiment grid before reporting performance. Detailed implementation guidance is in `INTERVIEW_AND_INTEGRATION_CN.md`.

## Source report result (NOT replicated here)

Two environments, five random seeds each, 4 million steps per run, cost limit 25. On SafetySwimmerVelocity-v1: mean reward 89.86 versus 59.31 for standard PPO-Lag (+51%), mean cost 21.95 (<25), but reward standard deviation grew 14.39 → 59.53. On SafetyPointGoal1-v0 final reward was comparable (11.52 versus 11.74), with faster early cost decrease. These figures are from the team's report and should be described as historical team experiments, not output of this reconstructed module.

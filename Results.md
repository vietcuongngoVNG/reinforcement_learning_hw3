# 1. Differences in Learned Q-Values

## Near the cliff
Q-learning converges closely to the true optimal return ($Q^*(s, a)$) because its $\max_a$ update assumes greedy execution from the next step onward. For example, at (1, 1), moving Right yields -11.00 (reflecting the shortest remaining distance of 11 steps), while moving Down directly into the cliff gives -100.00. Moving Up away from the cliff gives around -12.8. SARSA assigns significantly lower values to states adjacent to the cliff because its on-policy update incorporates the $\varepsilon = 0.1$ probability of taking a random downward step into the cliff (-100). At (1, 1), moving Right (staying along the cliff edge) has a much worse value, so Up (-21.76) becomes strictly preferable to Right, pushing the policy away from the danger. 

## At the start state (0, 0)
Q-learning evaluates Up at -13.00 (the exact cost of the 13-step optimal path) and Right directly into the cliff at -100.00. SARSA evaluates Up lower (-21.31), because even when taking the safer upper route, the agent still suffers occasional random downward exploration steps.

# 2. Greedy Policy Paths: Lengths and Distance from the Cliff

## Q Learning
Starts at (0, 0), moves up 1, moves right, moves down 1 --> 13 steps

## SARSA
Starts at (0, 0), moves up 3, moves right, moves down 3 --> 17 steps

# 3. Total rewards during learning
During training, SARSA achieves a  higher mean total reward per episode than Q-learning.During training, both agents follow an $\varepsilon$-greedy behavior policy, meaning 10% of all actions are chosen uniformly at random. Because Q-learning walks directly along row 1 adjacent to the cliff, every random downward exploration step (probability $0.1 \times \frac{1}{4} = 2.5\%$ per step along the edge) causes an immediate cliff fall (-100 reward and episode reset).When exploration is turned off ($\varepsilon = 0$) to evaluate the final greedy policy, Q-learning never takes those accidental downward steps and outperforms SARSA (-13 vs. -17). Thus, Q-learning has superior offline (greedy) performance, whereas SARSA has superior online (exploratory) performance.

# 4. SARSA's on-policy update and Q-learning's off-policy update

# 5. Implications for safety
Cliff falls and distance: SARSA optimizes safety under exploration by keeping "distance buffer" from the cliff, drastically reducing catastrophic -100 cliff falls during training. Q-learning allows the cliff boundary, incurring frequent failures throughout training.

Does higher average reward imply safer behavior?

Not necessarily. A higher average reward only measures expected cumulative return, which can mask rare, catastrophic failures if the normal reward is high enough to offset occasional large penalties (for instance, if the cliff penalty were -25 instead of -100, Q-learning could achieve a higher mean reward than SARSA while still falling off the cliff regularly).

In safety-critical real-world applications (e.g., robotics or healthcare), training-time failures are unacceptable. On-policy methods like SARSA are preferable because they account for execution noise and exploration risk during learning.

# 6. Mean vs. median
The mean is sensitive to outliers. Because falling into the cliff gives -100, even a 20–30% failure rate per episode drags Q-learning's mean reward down.The median makes it robust to outliers.

Why the median hides failures: Because more than 50% of runs succeed in a given episode, the median completely ignores the lower half of cliff-fall episodes. Consequently, Q-learning's median reward curve sits above SARSA's, inverting the visual ranking seen in the mean plot and concealing Q-learning's frequent failures.

## Mean vs. Median Q-table paths & run-to-run variation
Comparison: Both the mean and median Q-tables yield the exact same greedy paths.

What this suggests: Even though individual runs experience noisy updates due to the high learning rate ($\alpha = 0.5$) and ongoing $\varepsilon$-greedy exploration, the underlying directional preferences (Up at (0, 0), Right along row 3 for SARSA vs. row 1 for Q-learning) are consistent across runs. Outliers shift the magnitude of individual Q-values (making mean Q-values near the cliff slightly more negative than median Q-values), but they do not alter the action ordering in the majority of runs.
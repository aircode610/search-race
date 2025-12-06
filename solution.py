"""
Racing Optimization with MCTS (Monte Carlo Tree Search)
Combined solution for Codingame submission
"""

import sys
import math
import random
import copy

# ============================================================================
# Configuration Parameters
# ============================================================================

# MCTS Parameters
MCTS_ITERATIONS = 90  # Number of MCTS iterations per turn (must fit in 50ms)
MCTS_EXPLORATION = 1.6  # UCB1 exploration constant (sqrt(2))
MCTS_ROLLOUT_DEPTH = 8  # Depth for rollout simulations
MCTS_MAX_DEPTH = 10  # Maximum tree depth

# Evaluation Function Weights
EVAL_DISTANCE_WEIGHT = 1.0  # Primary: minimize distance to checkpoint
EVAL_TURN_PENALTY = 0.1  # Penalty per turn used
EVAL_CHECKPOINT_BONUS = 10000.0  # Bonus per checkpoint visited
EVAL_SPEED_BONUS = 0.5  # Bonus for speed towards checkpoint

# Action Generation Parameters
ACTION_THRUST_MIN = 0
ACTION_THRUST_MAX = 200
ACTION_THRUST_PERTURBATION = 15  # ±thrust variation for neighbors
ACTION_TARGET_PERTURBATION = 500  # ±coordinate variation for neighbors
ACTION_GREEDY_THRUST = 200  # Thrust for greedy baseline

# Game Constants
CHECKPOINT_RADIUS = 600  # Units from center to trigger checkpoint
MAX_TURNS = 600  # Maximum turns allowed
MAX_ROTATION_PER_TURN = 18  # Maximum degrees car can rotate per turn
FRICTION = 0.85  # Velocity decay factor per turn

# Map Dimensions
MAP_WIDTH = 16000
MAP_HEIGHT = 9000

# ============================================================================
# Game State Representation
# ============================================================================

class GameState:
    """Represents the current state of the racing game."""
    
    def __init__(self, x, y, vx, vy, angle, checkpoint_index, checkpoints, turn=0, visited_checkpoints=None):
        """
        Initialize game state.
        
        Args:
            x, y: Car position
            vx, vy: Car velocity vector
            angle: Car heading angle in degrees (0-360, 0 = East)
            checkpoint_index: Index of next checkpoint to reach
            checkpoints: List of (x, y) checkpoint coordinates
            turn: Current turn number
            visited_checkpoints: Set of checkpoint indices already visited
        """
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.angle = float(angle)
        self.checkpoint_index = checkpoint_index
        self.checkpoints = checkpoints  # List of (x, y) tuples
        self.turn = turn
        self.visited_checkpoints = visited_checkpoints if visited_checkpoints is not None else set()
    
    def copy(self):
        """Create a deep copy of this game state."""
        return GameState(
            self.x, self.y, self.vx, self.vy, self.angle,
            self.checkpoint_index, self.checkpoints, self.turn,
            copy.deepcopy(self.visited_checkpoints)
        )
    
    def get_next_checkpoint(self):
        """Get the coordinates of the next checkpoint to reach."""
        if self.checkpoint_index < len(self.checkpoints):
            return self.checkpoints[self.checkpoint_index]
        return None
    
    def is_checkpoint_reached(self):
        """
        Check if the car's center is within checkpoint radius.
        Returns True if checkpoint is reached, False otherwise.
        """
        checkpoint = self.get_next_checkpoint()
        if checkpoint is None:
            return False
        
        checkpoint_x, checkpoint_y = checkpoint
        dx = self.x - checkpoint_x
        dy = self.y - checkpoint_y
        distance = math.sqrt(dx * dx + dy * dy)
        
        return distance <= CHECKPOINT_RADIUS
    
    def advance_checkpoint(self):
        """Mark current checkpoint as reached and advance to next."""
        if self.checkpoint_index < len(self.checkpoints):
            self.visited_checkpoints.add(self.checkpoint_index)
            # Move to next checkpoint (checkpoints repeat, so use modulo)
            self.checkpoint_index = (self.checkpoint_index + 1) % len(self.checkpoints)
    
    def get_distance_to_checkpoint(self):
        """Get distance from car to next checkpoint center."""
        checkpoint = self.get_next_checkpoint()
        if checkpoint is None:
            return float('inf')
        
        checkpoint_x, checkpoint_y = checkpoint
        dx = self.x - checkpoint_x
        dy = self.y - checkpoint_y
        return math.sqrt(dx * dx + dy * dy)
    
    def get_angle_to_checkpoint(self):
        """
        Get angle in degrees from car to next checkpoint.
        Returns angle in degrees (0-360, 0 = East).
        """
        checkpoint = self.get_next_checkpoint()
        if checkpoint is None:
            return 0.0
        
        checkpoint_x, checkpoint_y = checkpoint
        dx = checkpoint_x - self.x
        dy = checkpoint_y - self.y
        
        # Calculate angle in radians, then convert to degrees
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)
        
        # Normalize to 0-360
        if angle_deg < 0:
            angle_deg += 360.0
        
        return angle_deg

# ============================================================================
# Physics Simulation
# ============================================================================

def normalize_angle(angle):
    """Normalize angle to 0-360 range."""
    while angle < 0:
        angle += 360.0
    while angle >= 360:
        angle -= 360.0
    return angle


def angle_difference(angle1, angle2):
    """
    Calculate the shortest angular difference between two angles.
    Returns difference in degrees (-180 to 180).
    """
    diff = angle2 - angle1
    if diff > 180:
        diff -= 360
    elif diff < -180:
        diff += 360
    return diff


def apply_action(state, target_x, target_y, thrust):
    """
    Apply one action (target point and thrust) to the game state.
    Modifies the state in place according to the physics rules.
    
    Args:
        state: GameState object to modify
        target_x, target_y: Target point to face towards
        thrust: Thrust value (0-200)
    """
    # Step 1: Calculate angle to target
    dx = target_x - state.x
    dy = target_y - state.y
    target_angle_rad = math.atan2(dy, dx)
    target_angle = math.degrees(target_angle_rad)
    if target_angle < 0:
        target_angle += 360.0
    
    # Step 2: Rotate towards target (max 18 degrees per turn)
    angle_diff = angle_difference(state.angle, target_angle)
    rotation = max(-MAX_ROTATION_PER_TURN, 
                   min(MAX_ROTATION_PER_TURN, angle_diff))
    state.angle = normalize_angle(state.angle + rotation)
    
    # Step 3: Apply thrust in the direction of current heading
    angle_rad = math.radians(state.angle)
    thrust_x = math.cos(angle_rad) * thrust
    thrust_y = math.sin(angle_rad) * thrust
    
    # Step 4: Update velocity: v_new = v_old + thrust_vector
    state.vx += thrust_x
    state.vy += thrust_y
    
    # Step 5: Update position: pos_new = pos_old + velocity
    state.x += state.vx
    state.y += state.vy
    
    # Step 6: Apply friction: velocity *= 0.85
    state.vx *= FRICTION
    state.vy *= FRICTION
    
    # Step 7: Truncate values (as per game rules)
    state.x = math.trunc(state.x)
    state.y = math.trunc(state.y)
    state.vx = math.trunc(state.vx)
    state.vy = math.trunc(state.vy)
    state.angle = round(state.angle)
    
    # Increment turn counter
    state.turn += 1
    
    # Check if checkpoint is reached and advance if so
    if state.is_checkpoint_reached():
        state.advance_checkpoint()


def simulate_turns(state, actions, num_turns):
    """
    Simulate multiple turns with a sequence of actions.
    
    Args:
        state: GameState object (will be copied, not modified)
        actions: List of (target_x, target_y, thrust) tuples
        num_turns: Number of turns to simulate
    
    Returns:
        New GameState object after simulation
    """
    sim_state = state.copy()
    
    for i in range(num_turns):
        if i < len(actions):
            target_x, target_y, thrust = actions[i]
        else:
            # If we run out of actions, use last action or default
            if actions:
                target_x, target_y, thrust = actions[-1]
            else:
                # Default: aim at checkpoint with max thrust
                checkpoint = sim_state.get_next_checkpoint()
                if checkpoint:
                    target_x, target_y = checkpoint
                    thrust = ACTION_GREEDY_THRUST
                else:
                    target_x, target_y = sim_state.x, sim_state.y
                    thrust = 0
        
        apply_action(sim_state, target_x, target_y, thrust)
        
        # Early termination if we've used too many turns
        if sim_state.turn >= MAX_TURNS:
            break
    
    return sim_state

# ============================================================================
# Evaluation Function
# ============================================================================

def evaluate_state(state):
    """
    Evaluate a game state and return a score.
    Higher scores are better.
    
    Args:
        state: GameState object to evaluate
    
    Returns:
        Numeric score (higher is better)
    """
    score = 0.0
    
    # Primary: Minimize distance to next checkpoint
    distance = state.get_distance_to_checkpoint()
    score -= distance * EVAL_DISTANCE_WEIGHT
    
    # Secondary: Maximize checkpoints visited (large bonus)
    checkpoints_visited = len(state.visited_checkpoints)
    score += checkpoints_visited * EVAL_CHECKPOINT_BONUS
    
    # Penalty: Minimize turns used
    score -= state.turn * EVAL_TURN_PENALTY
    
    # Bonus/Penalty: Speed towards checkpoint
    checkpoint = state.get_next_checkpoint()
    if checkpoint:
        checkpoint_x, checkpoint_y = checkpoint
        # Calculate direction to checkpoint
        dx = checkpoint_x - state.x
        dy = checkpoint_y - state.y
        dist_to_checkpoint = (dx * dx + dy * dy) ** 0.5
        
        if dist_to_checkpoint > 0:
            # Normalize direction vector
            dir_x = dx / dist_to_checkpoint
            dir_y = dy / dist_to_checkpoint
            
            # Calculate speed in direction of checkpoint
            speed_towards = state.vx * dir_x + state.vy * dir_y
            
            # Calculate total speed
            total_speed = math.sqrt(state.vx * state.vx + state.vy * state.vy)
            
            # Calculate perpendicular (tangential) speed - this causes drifting
            speed_perpendicular = math.sqrt(max(0, total_speed * total_speed - speed_towards * speed_towards))
            
            # If close to checkpoint, penalize problematic movement
            if distance < CHECKPOINT_RADIUS * 1.2:
                # Within checkpoint range - sliding mode, be lenient
                if speed_towards < 0:
                    # Moving away - penalty but not too harsh
                    score -= abs(speed_towards) * 8.0
                elif speed_perpendicular > 200:
                    # Very high tangential speed - moderate penalty
                    score -= speed_perpendicular * 2.0
                elif total_speed > 300:
                    # Very high speed - light penalty
                    score -= (total_speed - 300) * 1.0
                elif speed_towards > 0:
                    # Moving towards - good! Bonus for any forward movement
                    score += speed_towards * EVAL_SPEED_BONUS * 2.5
                    # Extra bonus for being very close
                    score += (CHECKPOINT_RADIUS * 1.2 - distance) * 0.5
            elif distance < CHECKPOINT_RADIUS * 2.5:
                # Very close - moderate penalties
                if speed_towards < 0:
                    # Moving away from checkpoint - heavy penalty
                    score -= abs(speed_towards) * 18.0
                elif speed_perpendicular > 100:
                    # High tangential speed causes drifting - heavy penalty
                    score -= speed_perpendicular * 4.5
                elif total_speed > 250:
                    # High total speed when very close - moderate penalty
                    score -= (total_speed - 250) * 2.5
                elif speed_towards > 0 and total_speed < 180:
                    # Moving towards at reasonable speed - good, bonus
                    score += speed_towards * EVAL_SPEED_BONUS * 3.0
                elif speed_towards > 0:
                    # Moving towards - bonus
                    score += speed_towards * EVAL_SPEED_BONUS * 2.0
            elif distance < CHECKPOINT_RADIUS * 5:
                # Moderately close - moderate penalties
                if speed_towards < 0:
                    # Moving away - heavy penalty
                    score -= abs(speed_towards) * 15.0
                elif speed_perpendicular > 150:
                    # High tangential speed - penalty
                    score -= speed_perpendicular * 3.0
                elif total_speed > 300:
                    # High speed when close - penalty
                    score -= (total_speed - 300) * 2.5
                elif speed_towards > 0:
                    # Moving towards - bonus
                    score += speed_towards * EVAL_SPEED_BONUS * 2.0
            elif distance < CHECKPOINT_RADIUS * 8:
                # Getting close - light penalties
                if speed_towards < 0:
                    # Moving away - penalty
                    score -= abs(speed_towards) * 8.0
                elif speed_perpendicular > 200:
                    # High tangential speed - light penalty
                    score -= speed_perpendicular * 1.0
                elif total_speed > 400:
                    # Very high speed - penalty
                    score -= (total_speed - 400) * 1.5
                elif speed_towards > 0:
                    # Moving towards - bonus
                    score += speed_towards * EVAL_SPEED_BONUS * 1.5
            else:
                # Far from checkpoint - bonus for speed towards
                if speed_towards > 0:
                    score += speed_towards * EVAL_SPEED_BONUS
            
            # ALIGNMENT BONUS: Reward alignment with next checkpoint for sequential completion
            if state.checkpoint_index + 1 < len(state.checkpoints):
                next_checkpoint = state.checkpoints[(state.checkpoint_index + 1) % len(state.checkpoints)]
                next_x, next_y = next_checkpoint
                
                # Calculate direction from current checkpoint to next
                dx_next = next_x - checkpoint_x
                dy_next = next_y - checkpoint_y
                dist_next = math.sqrt(dx_next * dx_next + dy_next * dy_next)
                
                if dist_next > 0:
                    dir_next_x = dx_next / dist_next
                    dir_next_y = dy_next / dist_next
                    
                    # Calculate how well our velocity aligns with direction to next checkpoint
                    velocity_alignment = state.vx * dir_next_x + state.vy * dir_next_y
                    
                    # When close to current checkpoint, reward alignment for next checkpoint
                    if distance < CHECKPOINT_RADIUS * 3:
                        # Strong bonus for good alignment when near checkpoint
                        if velocity_alignment > 0:
                            alignment_bonus = velocity_alignment * 2.0
                            # Extra bonus if next checkpoint is close (can do back-to-back)
                            if dist_next < CHECKPOINT_RADIUS * 5:
                                alignment_bonus *= 1.5
                            score += alignment_bonus
                    
                    # When moderately close, start rewarding alignment
                    elif distance < CHECKPOINT_RADIUS * 6:
                        if velocity_alignment > 0:
                            score += velocity_alignment * 0.5
            
            # PENALTY: Heavily penalize overshooting (past checkpoint and moving away)
            if distance < CHECKPOINT_RADIUS * 1.5 and speed_towards < -50:
                # We're very close but moving away - this means we overshot
                score -= abs(speed_towards) * 10.0
    
    return score

# ============================================================================
# Action Generation
# ============================================================================

def generate_greedy_action(state):
    """
    Generate action that prioritizes checkpoint alignment for sequential completion.
    Plans ahead to set up trajectories through multiple checkpoints.
    
    Args:
        state: Current GameState
    
    Returns:
        Tuple (target_x, target_y, thrust)
    """
    checkpoint = state.get_next_checkpoint()
    if checkpoint:
        checkpoint_x, checkpoint_y = checkpoint
        
        # Get next checkpoint for alignment planning
        next_checkpoint = None
        if state.checkpoint_index + 1 < len(state.checkpoints):
            next_checkpoint = state.checkpoints[(state.checkpoint_index + 1) % len(state.checkpoints)]
        
        # Calculate distance to checkpoint
        dx = checkpoint_x - state.x
        dy = checkpoint_y - state.y
        distance = math.sqrt(dx * dx + dy * dy)
        
        # Calculate total speed
        speed = math.sqrt(state.vx * state.vx + state.vy * state.vy)
        
        # Calculate direction to checkpoint
        if distance > 0:
            dir_x = dx / distance
            dir_y = dy / distance
        else:
            dir_x = 0
            dir_y = 0
        
        # Calculate velocity component towards checkpoint
        speed_towards = state.vx * dir_x + state.vy * dir_y
        
        # Calculate perpendicular speed (tangential to checkpoint)
        speed_perpendicular = math.sqrt(max(0, speed * speed - speed_towards * speed_towards))
        
        # Determine target point - prioritize alignment with next checkpoint
        target_x = checkpoint_x
        target_y = checkpoint_y
        
        # ALIGNMENT PLANNING: Adjust target to set up for next checkpoint
        if next_checkpoint and distance < CHECKPOINT_RADIUS * 4:
            next_x, next_y = next_checkpoint
            # Calculate direction from current checkpoint to next
            dx_next = next_x - checkpoint_x
            dy_next = next_y - checkpoint_y
            dist_next = math.sqrt(dx_next * dx_next + dy_next * dy_next)
            
            if dist_next > 0:
                dir_next_x = dx_next / dist_next
                dir_next_y = dy_next / dist_next
                
                # When close to current checkpoint, aim to exit towards next checkpoint
                # This sets up a drift that can hit both checkpoints
                if distance < CHECKPOINT_RADIUS * 1.5:
                    # Very close - aim to exit checkpoint towards next one
                    # Offset target slightly in direction of next checkpoint
                    alignment_factor = 0.4  # How much to bias towards next checkpoint
                    target_x = checkpoint_x + dir_next_x * CHECKPOINT_RADIUS * alignment_factor
                    target_y = checkpoint_y + dir_next_y * CHECKPOINT_RADIUS * alignment_factor
                elif distance < CHECKPOINT_RADIUS * 3:
                    # Close - start aligning trajectory
                    alignment_factor = 0.25
                    target_x = checkpoint_x + dir_next_x * CHECKPOINT_RADIUS * alignment_factor
                    target_y = checkpoint_y + dir_next_y * CHECKPOINT_RADIUS * alignment_factor
        
        # BRAKING: Slow down when close to ensure we reach checkpoint
        if distance < CHECKPOINT_RADIUS * 1.2:
            # Within checkpoint range - ensure we reach it
            if speed_towards < 0:
                # Moving away - need to turn around
                thrust = max(60, min(120, int(90 - abs(speed_towards) / 4)))
            elif speed_perpendicular > 200:
                # Very high tangential speed - reduce to correct
                thrust = max(60, min(100, int(80 - speed_perpendicular / 6)))
            elif speed > 250:
                # High speed - reduce to ensure we don't overshoot
                thrust = max(50, min(90, int(80 - (speed - 250) / 5)))
            else:
                # Moderate speed - maintain to reach checkpoint
                thrust = max(70, min(110, int(80 + distance / 10)))
        
        elif distance < CHECKPOINT_RADIUS * 2.5:
            # Close - moderate braking to ensure we reach it
            if speed > 250 or speed_towards < 30:
                # Very high speed or barely moving - reduce thrust
                thrust = max(40, min(80, int(70 - (speed - 200) / 8)))
            elif speed_towards < 0:
                # Moving away - moderate thrust to turn
                thrust = max(50, min(90, int(70 - abs(speed_towards) / 4)))
            elif speed_perpendicular > 150:
                # High tangential speed - reduce to correct drift
                thrust = max(50, min(90, int(80 - speed_perpendicular / 6)))
            else:
                # Manageable - moderate thrust
                thrust = max(60, min(100, int(80 + (distance - CHECKPOINT_RADIUS * 1.2) / 15)))
        
        elif distance < CHECKPOINT_RADIUS * 5:
            # Moderately close - use lead point and moderate thrust
            if speed_towards > 0:
                # Use lead point to account for velocity
                lead_factor = min(0.4, speed_towards / 300.0)
                # Only apply lead point if not already using alignment target
                if not (next_checkpoint and distance < CHECKPOINT_RADIUS * 3):
                    target_x = checkpoint_x - state.vx * lead_factor
                    target_y = checkpoint_y - state.vy * lead_factor
            
            # Moderate thrust - balance between speed and control
            if speed > 250:
                thrust = max(80, int(150 - (speed - 250) / 3))
            elif speed_towards < 0:
                thrust = max(80, int(120 - abs(speed_towards) / 3))
            else:
                thrust = max(120, int(ACTION_GREEDY_THRUST * 0.75))
        
        elif distance < CHECKPOINT_RADIUS * 8:
            # Getting close - maintain good speed but prepare for alignment
            if speed_towards > 0:
                # Use small lead point
                lead_factor = min(0.3, speed_towards / 400.0)
                if not (next_checkpoint and distance < CHECKPOINT_RADIUS * 4):
                    target_x = checkpoint_x - state.vx * lead_factor
                    target_y = checkpoint_y - state.vy * lead_factor
            
            # Good thrust - maintain speed
            if speed > 300:
                thrust = max(120, int(180 - (speed - 300) / 4))
            else:
                thrust = max(160, int(ACTION_GREEDY_THRUST * 0.9))
        
        else:
            # Far away - use lead point and high thrust
            if speed_towards > 0:
                lead_factor = min(0.25, speed_towards / 500.0)
                target_x = checkpoint_x - state.vx * lead_factor
                target_y = checkpoint_y - state.vy * lead_factor
            
            # Max thrust when far
            thrust = ACTION_GREEDY_THRUST
        
        # Clamp thrust
        thrust = max(ACTION_THRUST_MIN, min(ACTION_THRUST_MAX, thrust))
    else:
        # Fallback: stay in place
        target_x, target_y = state.x, state.y
        thrust = 0
    
    return (target_x, target_y, thrust)


def generate_random_action(state):
    """
    Generate a random action.
    
    Args:
        state: Current GameState
    
    Returns:
        Tuple (target_x, target_y, thrust)
    """
    checkpoint = state.get_next_checkpoint()
    if checkpoint:
        checkpoint_x, checkpoint_y = checkpoint
        # Random point near checkpoint (within reasonable range)
        # Add some randomness but keep it somewhat near the checkpoint
        offset_range = 1000
        target_x = checkpoint_x + random.uniform(-offset_range, offset_range)
        target_y = checkpoint_y + random.uniform(-offset_range, offset_range)
    else:
        # Random point on map
        target_x = random.uniform(0, MAP_WIDTH)
        target_y = random.uniform(0, MAP_HEIGHT)
    
    # Random thrust
    thrust = random.randint(ACTION_THRUST_MIN, ACTION_THRUST_MAX)
    
    return (target_x, target_y, thrust)


def generate_neighbor_action(current_action, state=None):
    """
    Generate a neighbor action by perturbing the current action.
    If state is provided, biases towards braking when close to checkpoint.
    
    Args:
        current_action: Tuple (target_x, target_y, thrust)
        state: Optional GameState to check distance to checkpoint
    
    Returns:
        Tuple (target_x, target_y, thrust) - perturbed version
    """
    target_x, target_y, thrust = current_action
    
    # Perturb target coordinates
    target_x += random.uniform(-ACTION_TARGET_PERTURBATION, 
                               ACTION_TARGET_PERTURBATION)
    target_y += random.uniform(-ACTION_TARGET_PERTURBATION, 
                               ACTION_TARGET_PERTURBATION)
    
    # Perturb thrust - bias towards lower thrust if close to checkpoint
    if state:
        distance = state.get_distance_to_checkpoint()
        speed = math.sqrt(state.vx * state.vx + state.vy * state.vy)
        
        if distance < CHECKPOINT_RADIUS * 1.2:
            # Within sliding range - allow moderate thrust exploration
            # Slight bias towards lower thrust, but allow sliding
            thrust_change = random.randint(-ACTION_THRUST_PERTURBATION, 
                                          ACTION_THRUST_PERTURBATION)
            if speed > 250:
                # Very high speed - moderate bias towards lower thrust
                thrust_change = random.randint(-int(ACTION_THRUST_PERTURBATION * 1.5), 
                                              ACTION_THRUST_PERTURBATION // 2)
        elif distance < CHECKPOINT_RADIUS * 3:
            # Very close - strongly bias towards lower thrust
            thrust_change = random.randint(-ACTION_THRUST_PERTURBATION * 2, 
                                          ACTION_THRUST_PERTURBATION)
            if speed > 200:
                # High speed - even more bias towards braking
                thrust_change = random.randint(-ACTION_THRUST_PERTURBATION * 3, 
                                              ACTION_THRUST_PERTURBATION // 2)
        elif distance < CHECKPOINT_RADIUS * 5:
            # Moderately close - bias towards lower thrust
            thrust_change = random.randint(-int(ACTION_THRUST_PERTURBATION * 1.5), 
                                          ACTION_THRUST_PERTURBATION)
        else:
            # Far - normal perturbation
            thrust_change = random.randint(-ACTION_THRUST_PERTURBATION, 
                                          ACTION_THRUST_PERTURBATION)
    else:
        # No state info - normal perturbation
        thrust_change = random.randint(-ACTION_THRUST_PERTURBATION, 
                                      ACTION_THRUST_PERTURBATION)
    
    thrust = int(thrust + thrust_change)
    thrust = max(ACTION_THRUST_MIN, 
                min(ACTION_THRUST_MAX, thrust))
    
    return (target_x, target_y, thrust)


def generate_action_sequence(state, length, strategy='mixed'):
    """
    Generate a sequence of actions.
    
    Args:
        state: Current GameState
        length: Number of actions in sequence
        strategy: 'greedy', 'random', or 'mixed'
    
    Returns:
        List of (target_x, target_y, thrust) tuples
    """
    actions = []
    
    if strategy == 'greedy':
        for _ in range(length):
            actions.append(generate_greedy_action(state))
    elif strategy == 'random':
        for _ in range(length):
            actions.append(generate_random_action(state))
    else:  # mixed: start with greedy, add some randomness
        for i in range(length):
            if i < length // 2:
                actions.append(generate_greedy_action(state))
            else:
                actions.append(generate_random_action(state))
    
    return actions

# ============================================================================
# MCTS (Monte Carlo Tree Search)
# ============================================================================

class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(self, state, action=None, parent=None):
        self.state = state
        self.action = action  # Action that led to this node
        self.parent = parent
        self.children = []
        self.visits = 0
        self.total_score = 0.0
        self.untried_actions = []
    
    def is_fully_expanded(self):
        """Check if all actions have been tried."""
        return len(self.untried_actions) == 0 and len(self.children) > 0
    
    def is_terminal(self):
        """Check if this is a terminal node."""
        return self.state.turn >= MAX_TURNS
    
    def ucb1_value(self):
        """Calculate UCB1 value for selection."""
        if self.visits == 0:
            return float('inf')
        
        exploitation = self.total_score / self.visits
        exploration = MCTS_EXPLORATION * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration
    
    def select_child(self):
        """Select child with highest UCB1 value."""
        return max(self.children, key=lambda c: c.ucb1_value())
    
    def expand(self):
        """Expand node by adding a new child."""
        if len(self.untried_actions) == 0:
            return None
        
        # Select an untried action
        action = self.untried_actions.pop()
        
        # Apply action to create new state
        new_state = self.state.copy()
        target_x, target_y, thrust = action
        apply_action(new_state, target_x, target_y, thrust)
        
        # Create child node
        child = MCTSNode(new_state, action, self)
        self.children.append(child)
        return child
    
    def update(self, score):
        """Update node statistics."""
        self.visits += 1
        self.total_score += score
    
    def backpropagate(self, score):
        """Backpropagate score up the tree."""
        self.update(score)
        if self.parent:
            self.parent.backpropagate(score)


def generate_candidate_actions(state, num_actions=5):
    """
    Generate a set of candidate actions for MCTS expansion.
    Includes alignment-focused actions for sequential checkpoint completion.
    
    Args:
        state: Current GameState
        num_actions: Number of candidate actions to generate
    
    Returns:
        List of (target_x, target_y, thrust) tuples
    """
    actions = []
    checkpoint = state.get_next_checkpoint()
    distance = state.get_distance_to_checkpoint()
    
    # Always include greedy action (which includes alignment planning)
    actions.append(generate_greedy_action(state))
    
    # When close to checkpoint, add alignment-focused actions
    if checkpoint and distance < CHECKPOINT_RADIUS * 4:
        checkpoint_x, checkpoint_y = checkpoint
        
        # Get next checkpoint for alignment
        if state.checkpoint_index + 1 < len(state.checkpoints):
            next_checkpoint = state.checkpoints[(state.checkpoint_index + 1) % len(state.checkpoints)]
            next_x, next_y = next_checkpoint
            
            # Calculate direction to next checkpoint
            dx_next = next_x - checkpoint_x
            dy_next = next_y - checkpoint_y
            dist_next = math.sqrt(dx_next * dx_next + dy_next * dy_next)
            
            if dist_next > 0:
                dir_next_x = dx_next / dist_next
                dir_next_y = dy_next / dist_next
                
                # Action: Aim to exit current checkpoint towards next one
                if distance < CHECKPOINT_RADIUS * 2:
                    # Strong alignment action - aim between checkpoints
                    alignment_target_x = checkpoint_x + dir_next_x * CHECKPOINT_RADIUS * 0.5
                    alignment_target_y = checkpoint_y + dir_next_y * CHECKPOINT_RADIUS * 0.5
                    # Moderate thrust to allow sliding through
                    alignment_thrust = max(70, min(110, 90))
                    actions.append((alignment_target_x, alignment_target_y, alignment_thrust))
                
                # Action: Direct alignment - aim at next checkpoint from current position
                if distance < CHECKPOINT_RADIUS * 3 and dist_next < CHECKPOINT_RADIUS * 6:
                    # When close to current and next is nearby, try direct alignment
                    actions.append((next_x, next_y, max(80, min(120, 100))))
    
    # Generate variations of greedy action
    greedy_action = actions[0]
    remaining = num_actions - len(actions)
    for _ in range(remaining):
        # Generate neighbor of greedy action
        neighbor = generate_neighbor_action(greedy_action, state)
        actions.append(neighbor)
    
    return actions


def rollout(state, depth):
    """
    Perform a rollout simulation from given state.
    
    Args:
        state: GameState to start rollout from
        depth: Number of steps to simulate
    
    Returns:
        Final score after rollout
    """
    sim_state = state.copy()
    
    for _ in range(depth):
        if sim_state.turn >= MAX_TURNS:
            break
        
        # Use greedy action for rollout (fast and reasonable)
        action = generate_greedy_action(sim_state)
        target_x, target_y, thrust = action
        apply_action(sim_state, target_x, target_y, thrust)
    
    return evaluate_state(sim_state)


def mcts_search(state):
    """
    Run MCTS to find optimal action.
    
    Args:
        state: Current GameState
    
    Returns:
        Tuple (best_action, best_score) where best_action is (target_x, target_y, thrust)
    """
    # Create root node
    root = MCTSNode(state)
    root.untried_actions = generate_candidate_actions(state, num_actions=6)
    
    # MCTS iterations
    for iteration in range(MCTS_ITERATIONS):
        # Selection: traverse tree to leaf
        node = root
        depth = 0
        
        while node.is_fully_expanded() and not node.is_terminal() and depth < MCTS_MAX_DEPTH:
            node = node.select_child()
            depth += 1
        
        # Expansion: add new child if not terminal
        if not node.is_terminal() and depth < MCTS_MAX_DEPTH:
            if len(node.untried_actions) == 0:
                # Generate new candidate actions for this node
                node.untried_actions = generate_candidate_actions(node.state, num_actions=4)
            
            if len(node.untried_actions) > 0:
                node = node.expand()
                if node is None:
                    break
                depth += 1
        
        # Simulation: rollout from this node
        if node and not node.is_terminal():
            score = rollout(node.state, MCTS_ROLLOUT_DEPTH)
        else:
            # Terminal node, evaluate directly
            score = evaluate_state(node.state)
        
        # Backpropagation: update statistics
        if node:
            node.backpropagate(score)
    
    # Select best action (most visited child)
    if len(root.children) == 0:
        # Fallback to greedy if no children
        return generate_greedy_action(state), evaluate_state(state)
    
    best_child = max(root.children, key=lambda c: c.visits)
    return best_child.action, best_child.total_score / max(best_child.visits, 1)



# ============================================================================
# Main Game Loop
# ============================================================================

def main():
    # Read initial checkpoints
    checkpoints = []
    checkpoint_count = int(input())
    
    for i in range(checkpoint_count):
        checkpoint_x, checkpoint_y = [int(j) for j in input().split()]
        checkpoints.append((checkpoint_x, checkpoint_y))
    
    # Game loop
    while True:
        # Read current game state
        checkpoint_index, x, y, vx, vy, angle = [int(i) for i in input().split()]
        
        # Create game state object
        state = GameState(x, y, vx, vy, angle, checkpoint_index, checkpoints)
        
        # Run MCTS to find best action
        best_action, score = mcts_search(state)
        target_x, target_y, thrust = best_action
        
        # Output action
        # Format: X Y THRUST [optional message]
        print(f"{int(target_x)} {int(target_y)} {thrust}")
        
        # Optional debug output
        # print(f"Debug: score={score:.2f}, dist={state.get_distance_to_checkpoint():.0f}", 
        #       file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()


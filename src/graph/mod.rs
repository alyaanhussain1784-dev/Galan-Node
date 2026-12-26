//! Pure graph layer: node contract, DAG wiring with cycle rejection and
//! dirty/hash propagation, and a pull-based cached evaluator.

pub mod dag;
pub mod evaluator;
pub mod node;

pub use dag::{Dag, GraphError, InputEdge};
pub use evaluator::{EvalError, EvalStats, Evaluator};
pub use node::{EvalContext, Node, NodeId};

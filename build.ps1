cargo build --release --target wasm32-unknown-unknown --manifest-path wasm/Cargo.toml
Copy-Item wasm/target/wasm32-unknown-unknown/release/carterify.wasm solver.wasm -Force

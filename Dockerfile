FROM rust:bookworm AS builder

WORKDIR /app

# Cache dependency compilation separately from application sources.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src/bin \
    && echo "pub fn _placeholder() {}" > src/lib.rs \
    && echo "fn main() {}" > src/bin/server.rs \
    && echo "fn main() {}" > src/bin/demo.rs \
    && cargo build --release --bin agentic-inbox-server --features server \
    && rm -rf src

COPY src ./src
RUN touch src/lib.rs src/bin/server.rs \
    && cargo build --release --locked --bin agentic-inbox-server --features server

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libssl3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /app/target/release/agentic-inbox-server /usr/local/bin/agentic-inbox-server

USER appuser
ENV PORT=8080
EXPOSE 8080

CMD ["/usr/local/bin/agentic-inbox-server"]

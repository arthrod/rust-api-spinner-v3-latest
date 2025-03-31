# Build stage
FROM rustlang/rust:nightly-slim as builder

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/app

# Enable the edition2024 feature
ENV RUSTUP_TOOLCHAIN=nightly

# Copy over manifests and source code
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests

# Build the application in release mode
RUN cargo build --release

# Runtime stage
FROM debian:bookworm-slim

# Install necessary runtime dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates netcat-openbsd curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the binary from the builder stage
COPY --from=builder /usr/src/app/target/release/api_spinner /app/api_spinner

# Expose the default port
EXPOSE 3002

# Set environment variables
ENV API_SPINNER_LISTEN_ADDR=0.0.0.0:3002
ENV RUST_LOG=api_spinner=info,tower_http=info

# Set the binary as executable
RUN chmod +x /app/api_spinner

# Health check - basic TCP check on the configured port
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 CMD nc -z localhost 3002 || exit 1

# Run the binary
CMD ["./api_spinner"]
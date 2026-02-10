.PHONY: help build run stop restart logs clean test

# Detect docker compose command
DOCKER_COMPOSE := $(shell command -v docker-compose 2>/dev/null || echo "docker compose")

help:
	@echo "Smart Receipt Analyzer - Docker Commands"
	@echo ""
	@echo "Usage:"
	@echo "  make build      - Build Docker image"
	@echo "  make run        - Run container"
	@echo "  make stop       - Stop container"
	@echo "  make restart    - Restart container"
	@echo "  make logs       - Show container logs"
	@echo "  make clean      - Remove container and image"
	@echo "  make test       - Test the deployment"

build:
	@echo "Building Docker image..."
	$(DOCKER_COMPOSE) build

run:
	@echo "Starting container..."
	$(DOCKER_COMPOSE) up -d
	@echo "✅ Container started at http://localhost:7860"

stop:
	@echo "Stopping container..."
	$(DOCKER_COMPOSE) down

restart: stop run

logs:
	$(DOCKER_COMPOSE) logs -f

clean:
	@echo "Cleaning up..."
	$(DOCKER_COMPOSE) down -v
	docker rmi smart-receipt-analyzer:latest 2>/dev/null || true

test:
	@echo "Testing deployment..."
	@sleep 5
	@curl -s http://localhost:7860 > /dev/null && echo "✅ Service is running" || echo "❌ Service is not responding"

#!/bin/bash
# Quick Docker run script

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Smart Receipt Analyzer - Docker Runner${NC}"
echo -e "${BLUE}========================================${NC}"

# Detect docker compose command
if command -v docker-compose &> /dev/null; then
    DOCKER_COMPOSE="docker-compose"
elif docker compose version &> /dev/null; then
    DOCKER_COMPOSE="docker compose"
else
    echo -e "${RED}❌ Docker Compose not found!${NC}"
    echo -e "\nInstall Docker Compose:"
    echo -e "  Ubuntu: sudo apt install docker-compose-plugin"
    echo -e "  Or: https://docs.docker.com/compose/install/"
    exit 1
fi

echo -e "${GREEN}Using: $DOCKER_COMPOSE${NC}"

# Check if .env exists
if [ ! -f .env ]; then
    echo -e "${GREEN}Creating .env file...${NC}"
    echo "GOOGLE_API_KEY=your_api_key_here" > .env
    echo "⚠️  Please edit .env and add your Google API key"
fi

# Build image
echo -e "\n${GREEN}Building Docker image...${NC}"
$DOCKER_COMPOSE build

# Run container
echo -e "\n${GREEN}Starting container...${NC}"
$DOCKER_COMPOSE up -d

# Show logs
echo -e "\n${GREEN}Container started!${NC}"
echo -e "📊 Access webapp: ${BLUE}http://localhost:7860${NC}"
echo -e "\nView logs:"
echo -e "  $DOCKER_COMPOSE logs -f"
echo -e "\nStop container:"
echo -e "  $DOCKER_COMPOSE down"

# Wait a bit and show status
sleep 3
$DOCKER_COMPOSE ps

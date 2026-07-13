# Requisitos: Docker Desktop corriendo localmente, y `az login` ya hecho.
# Construye la imagen localmente (con las rutas de MLflow parcheadas para
# el contenedor via prepare_docker_context.py), la sube al ACR, y
# crea/actualiza el contenedor en Azure Container Instances.

param(
    [string]$ResourceGroup = "rg-salva-ecg",
    [string]$Location = "eastus",
    [string]$AcrName = "acrsalvaecg",
    [string]$ContainerName = "aci-salva-ecg",
    [string]$ImageName = "ecg-clasificador",
    [string]$ImageTag = "latest"
)

function Invoke-Paso {
    param([string]$Descripcion, [scriptblock]$Comando)
    Write-Output $Descripcion
    & $Comando
    if ($LASTEXITCODE -ne 0) {
        Write-Output ""
        Write-Output "FALLO en: $Descripcion (codigo $LASTEXITCODE). Deteniendo el despliegue."
        exit $LASTEXITCODE
    }
}

Invoke-Paso "1/6 Preparando copia de mlflow.db con rutas de contenedor..." {
    python scripts\prepare_docker_context.py
}

Invoke-Paso "2/6 Resource group '$ResourceGroup' en '$Location'..." {
    az group create --name $ResourceGroup --location $Location --output none
}

$acrExistente = az acr list --resource-group $ResourceGroup --query "[?name=='$AcrName'].name" --output tsv
if (-not $acrExistente) {
    Invoke-Paso "3/6 Creando Azure Container Registry '$AcrName' (SKU Basic)..." {
        az acr create --name $AcrName --resource-group $ResourceGroup --sku Basic --admin-enabled true --output none
    }
} else {
    Write-Output "3/6 Azure Container Registry '$AcrName' ya existe, se reutiliza."
}

$acrServer = az acr show --name $AcrName --resource-group $ResourceGroup --query loginServer --output tsv

Invoke-Paso "4/6 Login de Docker contra el ACR..." {
    az acr login --name $AcrName
}

Invoke-Paso "5/6 Build y push de la imagen ($acrServer/${ImageName}:${ImageTag})..." {
    docker build -t "${acrServer}/${ImageName}:${ImageTag}" .
}
Invoke-Paso "    Subiendo imagen al ACR..." {
    docker push "${acrServer}/${ImageName}:${ImageTag}"
}

$acrUser = az acr credential show --name $AcrName --query username --output tsv
$acrPass = az acr credential show --name $AcrName --query "passwords[0].value" --output tsv

Invoke-Paso "6/6 Creando/actualizando el contenedor en ACI..." {
    az container create `
        --resource-group $ResourceGroup `
        --name $ContainerName `
        --image "${acrServer}/${ImageName}:${ImageTag}" `
        --os-type Linux `
        --cpu 1 `
        --memory 2 `
        --registry-login-server $acrServer `
        --registry-username $acrUser `
        --registry-password $acrPass `
        --ports 8000 `
        --dns-name-label $ContainerName `
        --restart-policy Always `
        --output none
}

$fqdn = az container show --resource-group $ResourceGroup --name $ContainerName --query "ipAddress.fqdn" --output tsv

Write-Output ""
Write-Output "Desplegado. API disponible en:"
Write-Output "  http://${fqdn}:8000/salud"
Write-Output "  http://${fqdn}:8000/predecir"

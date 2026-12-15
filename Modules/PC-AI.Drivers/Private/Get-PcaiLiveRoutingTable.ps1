#Requires -Version 7.0
function Get-PcaiLiveRoutingTable {
    <#
    .SYNOPSIS
        Read the host's routes and interface metrics (read-only) for Get-PcaiAddressPlaneFinding.
    .DESCRIPTION
        Windows reads Get-NetRoute and Get-NetIPInterface, matching the table pcai-tb collects (address_plane.rs
        collect_live_routing_table). A host where either cmdlet is missing or fails returns empty lists and an Error
        message, so the caller reports "unchecked" instead of treating an empty table as proof of no overlap.
    .EXAMPLE
        $table = Get-PcaiLiveRoutingTable
        if ($table.Error) { Write-Warning $table.Error }
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param()

    try {
        $routes = @(Get-NetRoute -ErrorAction Stop | Select-Object DestinationPrefix, InterfaceIndex, InterfaceAlias, RouteMetric, Protocol)
        $interfaces = @(Get-NetIPInterface -ErrorAction Stop | Select-Object InterfaceIndex, InterfaceAlias, AddressFamily, InterfaceMetric)
        [pscustomobject]@{ Routes = $routes; Interfaces = $interfaces; Error = $null }
    } catch {
        [pscustomobject]@{ Routes = @(); Interfaces = @(); Error = $_.Exception.Message }
    }
}
